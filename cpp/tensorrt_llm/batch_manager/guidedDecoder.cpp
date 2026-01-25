/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/batch_manager/guidedDecoder.h"
#include "tensorrt_llm/batch_manager/decoderBuffers.h"
#include "tensorrt_llm/batch_manager/llmRequest.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/logitsBitmask.h"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <cstring>
#include <fstream>

using namespace tensorrt_llm::runtime;

namespace tensorrt_llm::batch_manager
{

// Trie node structure for constrained decoding - unique names to avoid conflicts with constraintManager.cpp
struct GuidedTrieNode
{
    std::unordered_map<int32_t, std::shared_ptr<GuidedTrieNode>> children;
    bool isEnd{false};
};

// Trie class for loading and traversing the trie - local to this file
class GuidedTrie
{
public:
    explicit GuidedTrie(SizeType32 vocabSize)
        : mRoot(std::make_shared<GuidedTrieNode>())
        , mVocabSize(vocabSize)
    {
    }

    void loadFromBinary(std::string const& path)
    {
        TLLM_LOG_INFO("GuidedDecoder::GuidedTrie loading from: %s", path.c_str());
        
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
        {
            TLLM_THROW("Failed to open trie file: %s", path.c_str());
        }

        uint32_t magic;
        file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        TLLM_LOG_INFO("Read magic: 0x%08X (expected 0x54524945)", magic);
        if (magic != 0x54524945) // 'TRIE'
        {
            TLLM_THROW("Invalid trie file format: magic=0x%08X", magic);
        }

        uint32_t numNodes;
        file.read(reinterpret_cast<char*>(&numNodes), sizeof(numNodes));
        TLLM_LOG_INFO("Read numNodes: %u", numNodes);
        
        if (numNodes > 50000000) // Sanity check: max 50M nodes
        {
            TLLM_THROW("Trie node count too large: %u (likely corrupt file)", numNodes);
        }

        std::vector<std::shared_ptr<GuidedTrieNode>> nodes(numNodes);
        for (uint32_t i = 0; i < numNodes; ++i)
        {
            nodes[i] = std::make_shared<GuidedTrieNode>();
        }
        TLLM_LOG_INFO("Allocated %u GuidedTrieNode objects", numNodes);

        size_t totalChildren = 0;
        for (uint32_t i = 0; i < numNodes; ++i)
        {
            uint32_t numChildren;
            file.read(reinterpret_cast<char*>(&numChildren), sizeof(numChildren));

            uint8_t isEnd;
            file.read(reinterpret_cast<char*>(&isEnd), sizeof(isEnd));
            nodes[i]->isEnd = (isEnd != 0);

            for (uint32_t j = 0; j < numChildren; ++j)
            {
                uint32_t tokenId, childIdx;
                file.read(reinterpret_cast<char*>(&tokenId), sizeof(tokenId));
                file.read(reinterpret_cast<char*>(&childIdx), sizeof(childIdx));
                
                if (childIdx >= numNodes)
                {
                    TLLM_THROW("Invalid child index at node %u: childIdx=%u >= numNodes=%u", 
                        i, childIdx, numNodes);
                }
                nodes[i]->children[static_cast<int32_t>(tokenId)] = nodes[childIdx];
                ++totalChildren;
            }
        }

        mRoot = nodes[0];
        TLLM_LOG_INFO("GuidedDecoder loaded trie: %u nodes, %zu children from %s", 
            numNodes, totalChildren, path.c_str());
    }

    GuidedTrieNode* getRoot()
    {
        return mRoot.get();
    }

    SizeType32 getVocabSize() const
    {
        return mVocabSize;
    }

private:
    std::shared_ptr<GuidedTrieNode> mRoot;
    SizeType32 mVocabSize;
};

GuidedDecoder::GuidedDecoder(executor::GuidedDecodingConfig const& guidedDecodingConfig, SizeType32 maxNumSequences,
    SizeType32 vocabSizePadded, nvinfer1::DataType logitsDtype, BufferManager const& runtimeBufferManager)
    : mGuidedDecodingBackend{guidedDecodingConfig.getBackend()}
    , mMaxNumSequences{maxNumSequences}
    , mVocabSizePadded{vocabSizePadded}
    , mBitmaskSize{common::ceilDiv(mVocabSizePadded, 32)}
    , mLogitsDtype{logitsDtype}
    , mCopyBufferManager{std::make_shared<CudaStream>()}
{
    TLLM_CHECK_WITH_INFO(mGuidedDecodingBackend != executor::GuidedDecodingConfig::GuidedDecodingBackend::kLLGUIDANCE,
        "LLGuidance is not supported for guided decoding in C++ runtime.");

    if (mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kXGRAMMAR)
    {
        mXGrammarMatchers.resize(mMaxNumSequences);
        xgrammar::VocabType vocabType = xgrammar::VocabType::RAW;
        bool addPrefixSpace = false;
        auto const& tokenizerStr = guidedDecodingConfig.getTokenizerStr();
        if (tokenizerStr)
        {
            auto const& metadata = xgrammar::TokenizerInfo::DetectMetadataFromHF(tokenizerStr.value());
            auto const& metadataJson = nlohmann::json::parse(metadata);
            vocabType = metadataJson.at("vocab_type").template get<xgrammar::VocabType>();
            addPrefixSpace = metadataJson.at("add_prefix_space").template get<bool>();
        }
        auto const& tokenizerInfo = xgrammar::TokenizerInfo(guidedDecodingConfig.getEncodedVocab().value(), vocabType,
            mVocabSizePadded, guidedDecodingConfig.getStopTokenIds(), addPrefixSpace);

        auto const cacheLimitGb = common::getFloatEnv("XGRAMMAR_CACHE_LIMIT_GB");
        mXGrammarCompiler = std::make_shared<xgrammar::GrammarCompiler>(tokenizerInfo, /*max_threads=*/8,
            /*cache_enabled=*/true,
            /*cache_limit_bytes=*/static_cast<long long>(cacheLimitGb.value_or(1.0f) * 1024 * 1024 * 1024));

        initTrieBuffers(runtimeBufferManager);
    }
    else if (mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE)
    {
        // Initialize trie-based constraint handling
        auto const& triePath = guidedDecodingConfig.getTriePath();
        TLLM_CHECK_WITH_INFO(triePath.has_value(), "Trie path must be set for TRIE backend");

        mTrie = std::make_shared<GuidedTrie>(mVocabSizePadded);
        mTrie->loadFromBinary(triePath.value());
        
        TLLM_CHECK_WITH_INFO(mTrie->getRoot() != nullptr, "Trie root is null after loading");
        TLLM_LOG_INFO("Trie loaded successfully, vocab size: %d, bitmask size: %d", 
            mVocabSizePadded, mBitmaskSize);

        mTrieCurrentNodes.resize(mMaxNumSequences, nullptr);
        
        // Pre-populate root bitmask cache
        auto const& rootBitmask = getTrieBitmask(mTrie->getRoot());
        TLLM_LOG_INFO("Root node has %zu allowed tokens", 
            std::count_if(rootBitmask.begin(), rootBitmask.end(), [](BitmaskT w) { return w != 0; }));

        initTrieBuffers(runtimeBufferManager);

        TLLM_LOG_INFO("GuidedDecoder initialized with TRIE backend");
    }
}

void GuidedDecoder::initTrieBuffers(BufferManager const& runtimeBufferManager)
{
    auto const logitsPtrDtype = BufferDataType{mLogitsDtype, false, true};
    auto constexpr bitmaskDtype = TRTDataType<BitmaskT>::value;
    auto constexpr bitmaskPtrDtype = TRTDataType<BitmaskT*>::value;

    mLogitsBitmask = runtimeBufferManager.gpu(ITensor::makeShape({mMaxNumSequences, mBitmaskSize}), bitmaskDtype);
    mLogitsBitmaskHost = BufferManager::pinned(ITensor::makeShape({mMaxNumSequences, mBitmaskSize}), bitmaskDtype);
    mLogitsBitmaskPtrVec = runtimeBufferManager.gpu(ITensor::makeShape({mMaxNumSequences}), bitmaskPtrDtype);
    mLogitsBitmaskPtrVecHost = BufferManager::pinned(ITensor::makeShape({mMaxNumSequences}), bitmaskPtrDtype);
    mLogitsPtrVec = runtimeBufferManager.gpu(ITensor::makeShape({mMaxNumSequences}), logitsPtrDtype);
    mLogitsPtrVecHost = BufferManager::pinned(ITensor::makeShape({mMaxNumSequences}), logitsPtrDtype);
}

std::vector<GuidedDecoder::BitmaskT> const& GuidedDecoder::getTrieBitmask(GuidedTrieNode const* node)
{
    std::lock_guard<std::mutex> lock(mTrieCacheMutex);

    // Handle null node - return empty bitmask (all tokens blocked)
    if (node == nullptr)
    {
        static std::vector<BitmaskT> emptyBitmask;
        if (emptyBitmask.size() != static_cast<size_t>(mBitmaskSize))
        {
            emptyBitmask.resize(mBitmaskSize, 0);
        }
        return emptyBitmask;
    }

    auto it = mTrieBitmaskCache.find(node);
    if (it != mTrieBitmaskCache.end())
    {
        return it->second;
    }

    std::vector<BitmaskT> bitmask(mBitmaskSize, 0);
    createTrieBitmask(node, bitmask);

    auto [insertIt, _] = mTrieBitmaskCache.emplace(node, std::move(bitmask));
    return insertIt->second;
}

void GuidedDecoder::createTrieBitmask(GuidedTrieNode const* node, std::vector<BitmaskT>& bitmask)
{
    TLLM_CHECK_WITH_INFO(node != nullptr, "Cannot create bitmask from null node");
    
    for (auto const& [tokenId, child] : node->children)
    {
        if (tokenId >= 0 && tokenId < mVocabSizePadded)
        {
            SizeType32 wordIdx = tokenId / 32;
            SizeType32 bitIdx = tokenId % 32;
            if (wordIdx < static_cast<SizeType32>(bitmask.size()))
            {
                bitmask[wordIdx] |= (1U << bitIdx);
            }
        }
    }
}

void GuidedDecoder::build(ScheduledRequests const& scheduledRequests)
{
    if (mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kXGRAMMAR)
    {
        for (auto const& requests : {scheduledRequests.contextRequests, scheduledRequests.generationRequests})
        {
            for (auto const& llmReq : requests)
            {
                auto const& guidedDecodingParams = llmReq->getGuidedDecodingParams();
                if (!guidedDecodingParams.has_value())
                {
                    continue;
                }
                auto const seqSlot = llmReq->mSeqSlot.value();
                if (llmReq->isContextInitState() && llmReq->isFirstContextChunk())
                {
                    auto const& guideType = guidedDecodingParams->getGuideType();
                    auto const& guide = guidedDecodingParams->getGuide();
                    switch (guideType)
                    {
                    case executor::GuidedDecodingParams::GuideType::kJSON:
                    {
                        mXGrammarMatchers.at(seqSlot) = std::make_shared<xgrammar::GrammarMatcher>(
                            mXGrammarCompiler->CompileBuiltinJSONGrammar());
                        break;
                    }
                    case executor::GuidedDecodingParams::GuideType::kJSON_SCHEMA:
                    {
                        mXGrammarMatchers.at(seqSlot) = std::make_shared<xgrammar::GrammarMatcher>(
                            mXGrammarCompiler->CompileJSONSchema(guide.value()));
                        break;
                    }
                    case executor::GuidedDecodingParams::GuideType::kREGEX:
                    {
                        mXGrammarMatchers.at(seqSlot) = std::make_shared<xgrammar::GrammarMatcher>(
                            mXGrammarCompiler->CompileRegex(guide.value()));
                        break;
                    }
                    case executor::GuidedDecodingParams::GuideType::kEBNF_GRAMMAR:
                    {
                        mXGrammarMatchers.at(seqSlot) = std::make_shared<xgrammar::GrammarMatcher>(
                            mXGrammarCompiler->CompileGrammar(guide.value()));
                        break;
                    }
                    case executor::GuidedDecodingParams::GuideType::kSTRUCTURAL_TAG:
                    {
                        mXGrammarMatchers.at(seqSlot) = std::make_shared<xgrammar::GrammarMatcher>(
                            mXGrammarCompiler->CompileStructuralTag(guide.value()));
                        break;
                    }
                    default:
                    {
                        TLLM_THROW("Unsupported guide type.");
                    }
                    }
                }
                else if (llmReq->isGenerationInProgressState())
                {
                    mXGrammarMatchers.at(seqSlot)->AcceptToken(llmReq->getLastTokens(0));
                }
                else
                {
                    continue;
                }

                auto const logitsBitmask = ITensor::at(mLogitsBitmask, {seqSlot});
                auto const logitsBitmaskHost = ITensor::at(mLogitsBitmaskHost, {seqSlot});

                std::array<int64_t, 1> bitmaskShape{mBitmaskSize};
                DLTensor logitsBitmaskDlt{logitsBitmaskHost->data(), DLDevice{kDLCPU, 0}, 1, DLDataType{kDLInt, 32, 1},
                    bitmaskShape.data(), nullptr, 0};
                mXGrammarMatchers.at(seqSlot)->FillNextTokenBitmask(&logitsBitmaskDlt);
                mCopyBufferManager.copy(*logitsBitmaskHost, *logitsBitmask);
            }
        }
    }
    else if (mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE)
    {
        // Handle TRIE-based constrained decoding
        TLLM_LOG_INFO("GuidedDecoder::build TRIE - context=%zu, generation=%zu requests",
            scheduledRequests.contextRequests.size(), scheduledRequests.generationRequests.size());
        for (auto const& requests : {scheduledRequests.contextRequests, scheduledRequests.generationRequests})
        {
            for (auto const& llmReq : requests)
            {
                // For TRIE backend, all requests use the trie constraint
                auto const seqSlot = llmReq->mSeqSlot.value();

                if (llmReq->isContextInitState() && llmReq->isFirstContextChunk())
                {
                    // Initialize at root of trie
                    mTrieCurrentNodes[seqSlot] = mTrie->getRoot();
                }
                else if (llmReq->isGenerationInProgressState())
                {
                    // Advance trie based on last generated token
                    auto lastToken = llmReq->getLastTokens(0);
                    GuidedTrieNode* currentNode = mTrieCurrentNodes[seqSlot];
                    TLLM_LOG_INFO("DEBUG: Generation step - lastToken=%d, currentNode=%p", 
                        lastToken, (void*)currentNode);
                    if (currentNode == nullptr)
                    {
                        TLLM_LOG_INFO("DEBUG: currentNode is null, resetting to root");
                        currentNode = mTrie->getRoot();
                    }

                    auto it = currentNode->children.find(lastToken);
                    if (it != currentNode->children.end())
                    {
                        mTrieCurrentNodes[seqSlot] = it->second.get();
                        TLLM_LOG_INFO("DEBUG: Found child for token %d, new node=%p, numChildren=%zu", 
                            lastToken, (void*)mTrieCurrentNodes[seqSlot], 
                            mTrieCurrentNodes[seqSlot]->children.size());
                    }
                    else
                    {
                        TLLM_LOG_INFO("DEBUG: Token %d not found in %zu children, resetting to root",
                            lastToken, currentNode->children.size());
                        // Token not in trie, reset to root
                        mTrieCurrentNodes[seqSlot] = mTrie->getRoot();
                    }
                }
                else
                {
                    continue;
                }

                // Get cached bitmask for current node
                GuidedTrieNode const* currentNode = mTrieCurrentNodes[seqSlot];
                if (currentNode == nullptr)
                {
                    currentNode = mTrie->getRoot();
                }

                auto const& bitmask = getTrieBitmask(currentNode);
                
                // Debug: count set bits in bitmask and print child token IDs
                size_t setBits = 0;
                for (auto word : bitmask) {
                    setBits += __builtin_popcount(word);
                }
                
                // Print first few child token IDs
                std::string childTokens;
                int count = 0;
                for (auto const& [tokenId, child] : currentNode->children) {
                    if (count < 5) {
                        childTokens += std::to_string(tokenId) + " ";
                        count++;
                    }
                }
                TLLM_LOG_INFO("DEBUG: node=%p, numChildren=%zu, childTokens=[%s], allowedTokens=%zu", 
                    (void*)currentNode, currentNode->children.size(), childTokens.c_str(), setBits);
                
                // If single child, print which word has the bit set
                if (currentNode->children.size() == 1) {
                    auto tokenId = currentNode->children.begin()->first;
                    SizeType32 wordIdx = tokenId / 32;
                    SizeType32 bitIdx = tokenId % 32;
                    TLLM_LOG_INFO("DEBUG: Single child token=%d at bitmask[%d] bit %d, value=0x%08X",
                        tokenId, wordIdx, bitIdx, bitmask[wordIdx]);
                }

                // Copy bitmask to host buffer
                auto const logitsBitmaskHost = ITensor::at(mLogitsBitmaskHost, {seqSlot});
                std::memcpy(logitsBitmaskHost->data(), bitmask.data(), bitmask.size() * sizeof(BitmaskT));

                // Async copy to device
                auto const logitsBitmask = ITensor::at(mLogitsBitmask, {seqSlot});
                mCopyBufferManager.copy(*logitsBitmaskHost, *logitsBitmask);
            }
        }
    }
}

void GuidedDecoder::execute(DecoderInputBuffers const& decoderInputBuffers, BufferManager const& runtimeBufferManager)
{
    auto const& stream = runtimeBufferManager.getStream();

    CudaEvent event{};
    mCopyBufferManager.getStream().record(event);
    stream.wait(event);

    bool shouldApplyMask = (mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kXGRAMMAR
                               || mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE)
        && !decoderInputBuffers.decoderRequests.empty();

    if (shouldApplyMask)
    {
        SizeType32 batchIdx{0};
        for (size_t requestIdx = 0; requestIdx < decoderInputBuffers.decoderRequests.size(); ++requestIdx)
        {
            auto const& llmReq = decoderInputBuffers.decoderRequests.at(requestIdx);

            // For TRIE backend, process all requests; for XGRAMMAR, only those with guided params
            bool processRequest = (mGuidedDecodingBackend
                == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE);
            if (!processRequest)
            {
                auto const& guidedDecodingParams = llmReq->getGuidedDecodingParams();
                processRequest = guidedDecodingParams.has_value();
            }

            if (processRequest)
            {
                auto const seqSlot = llmReq->mSeqSlot.value();

                auto const& logits = decoderInputBuffers.decoderLogits.at(requestIdx);
                auto const logitsBitmask = ITensor::at(mLogitsBitmask, {seqSlot});

                *reinterpret_cast<void**>(ITensor::at(mLogitsPtrVecHost, {batchIdx})->data()) = logits->data();
                *reinterpret_cast<void**>(ITensor::at(mLogitsBitmaskPtrVecHost, {batchIdx})->data())
                    = logitsBitmask->data();

                ++batchIdx;
            }
        }

            if (batchIdx > 0)
        {
            TLLM_LOG_INFO("GuidedDecoder::execute applying TRIE mask to %d batches, vocabSize=%d, bitmaskSize=%d", 
                batchIdx, mVocabSizePadded, mBitmaskSize);
            runtimeBufferManager.copy(
                *ITensor::slice(mLogitsPtrVecHost, 0, batchIdx), *ITensor::slice(mLogitsPtrVec, 0, batchIdx));
            runtimeBufferManager.copy(*ITensor::slice(mLogitsBitmaskPtrVecHost, 0, batchIdx),
                *ITensor::slice(mLogitsBitmaskPtrVec, 0, batchIdx));
            runtimeBufferManager.getStream().synchronize();

            auto logitsBitmaskPtrVec = bufferCast<BitmaskT const*>(*mLogitsBitmaskPtrVec);
            TLLM_LOG_INFO("GuidedDecoder::execute logitsDtype=%d (FLOAT=0, HALF=1)", static_cast<int>(mLogitsDtype));
            if (mLogitsDtype == nvinfer1::DataType::kFLOAT)
            {
                auto logitsPtrVec = bufferCast<float*>(*mLogitsPtrVec);
                tensorrt_llm::kernels::invokeLogitsBitmask<float>(
                    logitsPtrVec, logitsBitmaskPtrVec, batchIdx, mVocabSizePadded, stream.get());
                stream.synchronize();
                TLLM_LOG_INFO("GuidedDecoder::execute kernel completed (float)");
            }
            else if (mLogitsDtype == nvinfer1::DataType::kHALF)
            {
                auto logitsPtrVec = bufferCast<half*>(*mLogitsPtrVec);
                tensorrt_llm::kernels::invokeLogitsBitmask<half>(
                    logitsPtrVec, logitsBitmaskPtrVec, batchIdx, mVocabSizePadded, stream.get());
                stream.synchronize();
                TLLM_LOG_INFO("GuidedDecoder::execute kernel completed (half)");
            }
            else
            {
                TLLM_THROW("Unsupported logits data type.");
            }
        }
    }
}

} // namespace tensorrt_llm::batch_manager
