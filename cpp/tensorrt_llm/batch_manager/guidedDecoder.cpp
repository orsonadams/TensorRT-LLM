/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <algorithm>
#include <cstring>
#include <fstream>

using namespace tensorrt_llm::runtime;

namespace tensorrt_llm::batch_manager
{

// Flat CSR trie for constrained decoding. Nodes are int32 indices (root = 0); children are
// stored in contiguous, per-node token-sorted ranges (binary-searchable) instead of a
// per-node unordered_map<int32,shared_ptr>. This drops per-node/per-edge heap + hashmap
// overhead by ~30x (e.g. ~20GB -> ~1GB for the gen_search 73M-SID trie). Terminal nodes carry
// isEnd; the masker allows the trie's EOS token at terminal nodes so no explicit EOS leaves are
// needed (halving the node count vs. materializing "...,EOS" paths).
class GuidedTrie
{
public:
    explicit GuidedTrie(SizeType32 vocabSize)
        : mVocabSize(vocabSize)
    {
    }

    void loadFromBinary(std::string const& path)
    {
        std::ifstream file(path, std::ios::binary);
        TLLM_CHECK_WITH_INFO(file.is_open(), "Failed to open trie file: %s", path.c_str());

        uint32_t magic;
        file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        TLLM_CHECK_WITH_INFO(magic == 0x54524945u, "Invalid trie file format: magic=0x%08X", magic); // 'TRIE'

        uint32_t numNodes;
        file.read(reinterpret_cast<char*>(&numNodes), sizeof(numNodes));

        // New in the CSR format: EOS token id follows numNodes in the header.
        int32_t eosTokenId;
        file.read(reinterpret_cast<char*>(&eosTokenId), sizeof(eosTokenId));
        mEosTokenId = eosTokenId;

        mNumNodes = static_cast<int32_t>(numNodes);
        mChildOffsets.assign(static_cast<size_t>(numNodes) + 1, 0);
        mIsEnd.assign(numNodes, 0);

        uint32_t cursor = 0;
        for (uint32_t i = 0; i < numNodes; ++i)
        {
            mChildOffsets[i] = cursor;

            uint32_t numChildren;
            file.read(reinterpret_cast<char*>(&numChildren), sizeof(numChildren));
            uint8_t isEnd;
            file.read(reinterpret_cast<char*>(&isEnd), sizeof(isEnd));
            mIsEnd[i] = isEnd;

            uint32_t const startEdge = cursor;
            for (uint32_t j = 0; j < numChildren; ++j)
            {
                uint32_t tokenId, childIdx;
                file.read(reinterpret_cast<char*>(&tokenId), sizeof(tokenId));
                file.read(reinterpret_cast<char*>(&childIdx), sizeof(childIdx));
                TLLM_CHECK_WITH_INFO(
                    childIdx < numNodes, "Invalid child index at node %u: childIdx=%u >= %u", i, childIdx, numNodes);
                mChildTokens.push_back(static_cast<int32_t>(tokenId));
                mChildNodes.push_back(static_cast<int32_t>(childIdx));
                ++cursor;
            }
            sortChildren(startEdge, cursor); // keep each node's children token-sorted for findChild
        }
        mChildOffsets[numNodes] = cursor;
        TLLM_LOG_INFO("GuidedDecoder loaded CSR trie: %u nodes, %u edges, eos=%d from %s", numNodes, cursor,
            mEosTokenId, path.c_str());
    }

    int32_t getRoot() const
    {
        return mNumNodes > 0 ? 0 : -1;
    }

    int32_t numNodes() const
    {
        return mNumNodes;
    }

    int32_t eosTokenId() const
    {
        return mEosTokenId;
    }

    bool isEnd(int32_t node) const
    {
        return mIsEnd[node] != 0;
    }

    // Child node index for the given token at node, or -1 if not present.
    int32_t findChild(int32_t node, int32_t token) const
    {
        uint32_t const b = mChildOffsets[node];
        uint32_t const e = mChildOffsets[node + 1];
        auto const first = mChildTokens.begin() + b;
        auto const last = mChildTokens.begin() + e;
        auto const it = std::lower_bound(first, last, token);
        if (it != last && *it == token)
        {
            return mChildNodes[b + static_cast<uint32_t>(it - first)];
        }
        return -1;
    }

    uint32_t childBegin(int32_t node) const
    {
        return mChildOffsets[node];
    }

    uint32_t childEnd(int32_t node) const
    {
        return mChildOffsets[node + 1];
    }

    int32_t childToken(uint32_t edge) const
    {
        return mChildTokens[edge];
    }

    SizeType32 getVocabSize() const
    {
        return mVocabSize;
    }

private:
    // Sort the child edges [begin, end) of a single node by token id (paired token/node arrays).
    void sortChildren(uint32_t begin, uint32_t end)
    {
        uint32_t const cnt = end - begin;
        if (cnt <= 1)
        {
            return;
        }
        std::vector<uint32_t> order(cnt);
        for (uint32_t i = 0; i < cnt; ++i)
        {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) { return mChildTokens[begin + a] < mChildTokens[begin + b]; });
        std::vector<int32_t> tokens(cnt), nodes(cnt);
        for (uint32_t i = 0; i < cnt; ++i)
        {
            tokens[i] = mChildTokens[begin + order[i]];
            nodes[i] = mChildNodes[begin + order[i]];
        }
        std::copy(tokens.begin(), tokens.end(), mChildTokens.begin() + begin);
        std::copy(nodes.begin(), nodes.end(), mChildNodes.begin() + begin);
    }

    SizeType32 mVocabSize;
    int32_t mNumNodes{0};
    int32_t mEosTokenId{-1};
    std::vector<uint32_t> mChildOffsets; // size numNodes + 1
    std::vector<int32_t> mChildTokens;   // size numEdges, token-sorted within each node
    std::vector<int32_t> mChildNodes;    // size numEdges, aligned with mChildTokens
    std::vector<uint8_t> mIsEnd;         // size numNodes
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
        
        TLLM_CHECK_WITH_INFO(mTrie->numNodes() > 0, "Trie is empty after loading");
        TLLM_LOG_INFO("Trie loaded successfully, vocab size: %d, bitmask size: %d",
            mVocabSizePadded, mBitmaskSize);

        mTrieCurrentNodes.resize(mMaxNumSequences, -1);
        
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

std::vector<GuidedDecoder::BitmaskT> const& GuidedDecoder::getTrieBitmask(int32_t node)
{
    std::lock_guard<std::mutex> lock(mTrieCacheMutex);

    // Handle invalid node - return empty bitmask (all tokens blocked)
    if (node < 0)
    {
        static std::vector<BitmaskT> emptyBitmask;
        if (emptyBitmask.size() != static_cast<size_t>(mBitmaskSize))
        {
            emptyBitmask.assign(mBitmaskSize, 0);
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

void GuidedDecoder::createTrieBitmask(int32_t node, std::vector<BitmaskT>& bitmask)
{
    TLLM_CHECK_WITH_INFO(node >= 0, "Cannot create bitmask from invalid node");

    auto const setBit = [&](int32_t tokenId)
    {
        if (tokenId >= 0 && tokenId < mVocabSizePadded)
        {
            SizeType32 const wordIdx = tokenId / 32;
            SizeType32 const bitIdx = tokenId % 32;
            if (wordIdx < static_cast<SizeType32>(bitmask.size()))
            {
                bitmask[wordIdx] |= (1U << bitIdx);
            }
        }
    };

    for (uint32_t edge = mTrie->childBegin(node); edge < mTrie->childEnd(node); ++edge)
    {
        setBit(mTrie->childToken(edge));
    }
    // Terminal node: allow the trie's EOS token so a completed valid sequence can end
    // (avoids materializing explicit "...,EOS" leaf nodes).
    if (mTrie->isEnd(node) && mTrie->eosTokenId() >= 0)
    {
        setBit(mTrie->eosTokenId());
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
        TLLM_LOG_DEBUG("GuidedDecoder::build TRIE - context=%zu, generation=%zu requests",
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
                    // Advance trie by the last generated token; reset to root if it left the trie.
                    auto const lastToken = static_cast<int32_t>(llmReq->getLastTokens(0));
                    int32_t currentNode = mTrieCurrentNodes[seqSlot];
                    if (currentNode < 0)
                    {
                        currentNode = mTrie->getRoot();
                    }
                    int32_t const child = mTrie->findChild(currentNode, lastToken);
                    mTrieCurrentNodes[seqSlot] = (child >= 0) ? child : mTrie->getRoot();
                }
                else
                {
                    continue;
                }

                int32_t currentNode = mTrieCurrentNodes[seqSlot];
                if (currentNode < 0)
                {
                    currentNode = mTrie->getRoot();
                }
                auto const& bitmask = getTrieBitmask(currentNode);

                // Copy bitmask to host buffer, then async copy to device
                auto const logitsBitmaskHost = ITensor::at(mLogitsBitmaskHost, {seqSlot});
                std::memcpy(logitsBitmaskHost->data(), bitmask.data(), bitmask.size() * sizeof(BitmaskT));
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
            TLLM_LOG_DEBUG("GuidedDecoder::execute applying TRIE mask to %d batches, vocabSize=%d, bitmaskSize=%d",
                batchIdx, mVocabSizePadded, mBitmaskSize);
            runtimeBufferManager.copy(
                *ITensor::slice(mLogitsPtrVecHost, 0, batchIdx), *ITensor::slice(mLogitsPtrVec, 0, batchIdx));
            runtimeBufferManager.copy(*ITensor::slice(mLogitsBitmaskPtrVecHost, 0, batchIdx),
                *ITensor::slice(mLogitsBitmaskPtrVec, 0, batchIdx));
            runtimeBufferManager.getStream().synchronize();

            auto logitsBitmaskPtrVec = bufferCast<BitmaskT const*>(*mLogitsBitmaskPtrVec);
            TLLM_LOG_DEBUG("GuidedDecoder::execute logitsDtype=%d (FLOAT=0, HALF=1)", static_cast<int>(mLogitsDtype));
            if (mLogitsDtype == nvinfer1::DataType::kFLOAT)
            {
                auto logitsPtrVec = bufferCast<float*>(*mLogitsPtrVec);
                tensorrt_llm::kernels::invokeLogitsBitmask<float>(
                    logitsPtrVec, logitsBitmaskPtrVec, batchIdx, mVocabSizePadded, stream.get());
                stream.synchronize();
                TLLM_LOG_DEBUG("GuidedDecoder::execute kernel completed (float)");
            }
            else if (mLogitsDtype == nvinfer1::DataType::kHALF)
            {
                auto logitsPtrVec = bufferCast<half*>(*mLogitsPtrVec);
                tensorrt_llm::kernels::invokeLogitsBitmask<half>(
                    logitsPtrVec, logitsBitmaskPtrVec, batchIdx, mVocabSizePadded, stream.get());
                stream.synchronize();
                TLLM_LOG_DEBUG("GuidedDecoder::execute kernel completed (half)");
            }
            else
            {
                TLLM_THROW("Unsupported logits data type.");
            }
        }
    }
}

} // namespace tensorrt_llm::batch_manager
