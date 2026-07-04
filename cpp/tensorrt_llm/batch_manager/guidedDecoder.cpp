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

        // Header: magic, version, numNodes, numEdges, eosTokenId.
        uint32_t magic;
        file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        TLLM_CHECK_WITH_INFO(magic == 0x54524945u, "Invalid trie file format: magic=0x%08X", magic); // 'TRIE'

        uint32_t version;
        file.read(reinterpret_cast<char*>(&version), sizeof(version));
        TLLM_CHECK_WITH_INFO(version == 2u, "Unsupported trie format version: %u (expected 2)", version);

        uint32_t numNodes, numEdges;
        file.read(reinterpret_cast<char*>(&numNodes), sizeof(numNodes));
        file.read(reinterpret_cast<char*>(&numEdges), sizeof(numEdges));
        file.read(reinterpret_cast<char*>(&mEosTokenId), sizeof(mEosTokenId));

        mNumNodes = static_cast<int32_t>(numNodes);

        // Native CSR arrays stored contiguously; read directly (O(file size), no per-node parse).
        // The builder writes each node's children token-sorted, so findChild can binary-search.
        mChildOffsets.resize(static_cast<size_t>(numNodes) + 1);
        mChildTokens.resize(numEdges);
        mChildNodes.resize(numEdges);
        mIsEnd.resize(numNodes);
        file.read(reinterpret_cast<char*>(mChildOffsets.data()), sizeof(uint32_t) * (static_cast<size_t>(numNodes) + 1));
        file.read(reinterpret_cast<char*>(mChildTokens.data()), sizeof(int32_t) * static_cast<size_t>(numEdges));
        file.read(reinterpret_cast<char*>(mChildNodes.data()), sizeof(int32_t) * static_cast<size_t>(numEdges));
        file.read(reinterpret_cast<char*>(mIsEnd.data()), sizeof(uint8_t) * static_cast<size_t>(numNodes));
        TLLM_CHECK_WITH_INFO(file.good(), "Truncated or unreadable trie file: %s", path.c_str());

        TLLM_LOG_INFO("GuidedDecoder loaded CSR trie: %u nodes, %u edges, eos=%d from %s", numNodes, numEdges,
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
    SizeType32 mVocabSize;
    int32_t mNumNodes{0};
    int32_t mEosTokenId{-1};
    std::vector<uint32_t> mChildOffsets; // size numNodes + 1
    std::vector<int32_t> mChildTokens;   // size numEdges, token-sorted within each node
    std::vector<int32_t> mChildNodes;    // size numEdges, aligned with mChildTokens
    std::vector<uint8_t> mIsEnd;         // size numNodes
};

GuidedDecoder::GuidedDecoder(executor::GuidedDecodingConfig const& guidedDecodingConfig, SizeType32 maxNumSequences,
    SizeType32 maxBeamWidth, SizeType32 vocabSizePadded, nvinfer1::DataType logitsDtype,
    BufferManager const& runtimeBufferManager)
    : mGuidedDecodingBackend{guidedDecodingConfig.getBackend()}
    , mMaxNumSequences{maxNumSequences}
    , mMaxBeamWidth{maxBeamWidth}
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

        // Off-trie beams may only emit EOS (fail closed without producing all -inf logits).
        mEosOnlyBitmask.assign(mBitmaskSize, 0);
        if (auto const eos = mTrie->eosTokenId(); eos >= 0 && eos < mVocabSizePadded)
        {
            mEosOnlyBitmask[eos / 32] |= (1U << (eos % 32));
        }

        // Pre-populate root bitmask cache
        auto const& rootBitmask = getTrieBitmask(mTrie->getRoot());
        TLLM_LOG_INFO("Root node has %zu allowed tokens",
            std::count_if(rootBitmask.begin(), rootBitmask.end(), [](BitmaskT w) { return w != 0; }));

        initTrieBuffers(runtimeBufferManager);

        TLLM_LOG_INFO("GuidedDecoder initialized with TRIE backend (per-beam, maxBeamWidth=%d)", mMaxBeamWidth);
    }
}

void GuidedDecoder::initTrieBuffers(BufferManager const& runtimeBufferManager)
{
    auto const logitsPtrDtype = BufferDataType{mLogitsDtype, false, true};
    auto constexpr bitmaskDtype = TRTDataType<BitmaskT>::value;
    auto constexpr bitmaskPtrDtype = TRTDataType<BitmaskT*>::value;

    auto const numRows = mMaxNumSequences * mMaxBeamWidth;
    mLogitsBitmask = runtimeBufferManager.gpu(ITensor::makeShape({numRows, mBitmaskSize}), bitmaskDtype);
    mLogitsBitmaskHost = BufferManager::pinned(ITensor::makeShape({numRows, mBitmaskSize}), bitmaskDtype);
    mLogitsBitmaskPtrVec = runtimeBufferManager.gpu(ITensor::makeShape({numRows}), bitmaskPtrDtype);
    mLogitsBitmaskPtrVecHost = BufferManager::pinned(ITensor::makeShape({numRows}), bitmaskPtrDtype);
    mLogitsPtrVec = runtimeBufferManager.gpu(ITensor::makeShape({numRows}), logitsPtrDtype);
    mLogitsPtrVecHost = BufferManager::pinned(ITensor::makeShape({numRows}), logitsPtrDtype);
}

std::vector<GuidedDecoder::BitmaskT> const& GuidedDecoder::getTrieBitmask(int32_t node)
{
    std::lock_guard<std::mutex> lock(mTrieCacheMutex);

    // Off-trie: allow only EOS so the beam terminates instead of sampling from all -inf logits.
    if (node < 0)
    {
        return mEosOnlyBitmask;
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

                // xgrammar keeps its per-request design: one state, beam 0's bitmask row.
                auto const logitsBitmask = ITensor::at(mLogitsBitmask, {seqSlot * mMaxBeamWidth});
                auto const logitsBitmaskHost = ITensor::at(mLogitsBitmaskHost, {seqSlot * mMaxBeamWidth});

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
        // Per-beam TRIE constraint. For each scheduled request, re-walk every beam's generated
        // tokens from the trie root (bounded by trie depth) and stage one bitmask row per beam.
        // At beam width > 1 the caller must have refreshed the request's beam token histories
        // via gatherTree (see needsGatheredBeamTokens); the raw slot buffers are stale after
        // beam-parent switches.
        TLLM_LOG_DEBUG("GuidedDecoder::build TRIE - context=%zu, generation=%zu requests",
            scheduledRequests.contextRequests.size(), scheduledRequests.generationRequests.size());
        auto const eosTokenId = mTrie->eosTokenId();
        for (auto const& requests : {scheduledRequests.contextRequests, scheduledRequests.generationRequests})
        {
            for (auto const& llmReq : requests)
            {
                // For TRIE backend, all requests use the trie constraint
                bool const isContextInit = llmReq->isContextInitState() && llmReq->isFirstContextChunk();
                if (!isContextInit && !llmReq->isGenerationInProgressState())
                {
                    continue;
                }

                auto const seqSlot = llmReq->mSeqSlot.value();
                auto const reqBeamWidth = llmReq->mSamplingConfig.beamWidth;
                TLLM_CHECK_WITH_INFO(reqBeamWidth <= mMaxBeamWidth,
                    "Request beam width %d exceeds GuidedDecoder maxBeamWidth %d", reqBeamWidth, mMaxBeamWidth);

                for (SizeType32 beam = 0; beam < reqBeamWidth; ++beam)
                {
                    int32_t node = mTrie->getRoot();
                    if (!isContextInit)
                    {
                        auto const& tokens = llmReq->getTokens(beam);
                        for (size_t pos = llmReq->mPromptLen; pos < tokens.size() && node >= 0; ++pos)
                        {
                            auto const token = static_cast<int32_t>(tokens[pos]);
                            if (token == eosTokenId)
                            {
                                node = -1; // finished beam: keep it terminated (EOS-only mask)
                                break;
                            }
                            node = mTrie->findChild(node, token);
                        }
                    }
                    auto const& bitmask = getTrieBitmask(node);

                    auto const row = seqSlot * mMaxBeamWidth + beam;
                    auto const logitsBitmaskHost = ITensor::at(mLogitsBitmaskHost, {row});
                    std::memcpy(logitsBitmaskHost->data(), bitmask.data(), bitmask.size() * sizeof(BitmaskT));
                }

                // Async copy this request's beam rows to device in one contiguous slab.
                auto const firstRow = seqSlot * mMaxBeamWidth;
                auto const hostSlab = ITensor::slice(mLogitsBitmaskHost, firstRow, reqBeamWidth);
                auto const deviceSlab = ITensor::slice(mLogitsBitmask, firstRow, reqBeamWidth);
                mCopyBufferManager.copy(*hostSlab, *deviceSlab);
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

                bool const isTrie
                    = mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE;
                // The per-request logits tensor holds one vocab row per beam. TRIE masks every
                // beam's row with its own bitmask; xgrammar keeps its per-request design (beam 0).
                auto const logitsRows
                    = static_cast<SizeType32>(ITensor::volume(logits->getShape()) / mVocabSizePadded);
                auto const numRows = isTrie ? std::min(llmReq->mSamplingConfig.beamWidth, logitsRows) : 1;
                auto const rowBytes = static_cast<size_t>(mVocabSizePadded)
                    * (mLogitsDtype == nvinfer1::DataType::kFLOAT ? sizeof(float) : sizeof(half));

                for (SizeType32 beam = 0; beam < numRows; ++beam)
                {
                    auto const logitsBitmask = ITensor::at(mLogitsBitmask, {seqSlot * mMaxBeamWidth + beam});
                    *reinterpret_cast<void**>(ITensor::at(mLogitsPtrVecHost, {batchIdx})->data())
                        = static_cast<char*>(logits->data()) + static_cast<size_t>(beam) * rowBytes;
                    *reinterpret_cast<void**>(ITensor::at(mLogitsBitmaskPtrVecHost, {batchIdx})->data())
                        = logitsBitmask->data();
                    ++batchIdx;
                }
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
