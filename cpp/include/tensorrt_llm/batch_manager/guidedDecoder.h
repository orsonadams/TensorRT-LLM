/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "tensorrt_llm/batch_manager/common.h"
#include "tensorrt_llm/executor/executor.h"
#include "tensorrt_llm/runtime/bufferManager.h"
#include "tensorrt_llm/runtime/iTensor.h"

#include <memory>
#include <mutex>
#include <unordered_map>

namespace xgrammar
{
class GrammarMatcher;
class GrammarCompiler;
} // namespace xgrammar

namespace tensorrt_llm::batch_manager
{
class DecoderInputBuffers;

// Forward declaration for trie-based constraint handling (flat CSR representation)
class GuidedTrie;

class GuidedDecoder
{
public:
    using TensorPtr = runtime::ITensor::SharedPtr;
    using SizeType32 = tensorrt_llm::runtime::SizeType32;
    using BitmaskT = uint32_t;

    GuidedDecoder(executor::GuidedDecodingConfig const& guidedDecodingConfig, SizeType32 maxNumSequences,
        SizeType32 maxBeamWidth, SizeType32 vocabSizePadded, nvinfer1::DataType logitsDtype,
        runtime::BufferManager const& runtimeBufferManager);
    void build(ScheduledRequests const& scheduledRequests);
    /// @param beamParentIds decoder parentIds [maxNumSequences, maxBeamWidth, maxSeqLen] (device),
    ///        or nullptr at beam width 1 / when beam search is inactive.
    /// @param beamTokenIds decoder (ungathered) ids [maxNumSequences, maxBeamWidth, maxSeqLen] (device).
    /// Both are only consumed by the device-resident TRIE path.
    void execute(DecoderInputBuffers const& decoderInputBuffers, runtime::BufferManager const& runtimeBufferManager,
        runtime::ITensor const* beamParentIds = nullptr, runtime::ITensor const* beamTokenIds = nullptr);

    /// @brief TRIE constraints are applied per beam; at beam width > 1 the caller must refresh
    /// each request's beam token histories (gatherTree) before build(), because the raw slot
    /// buffers go stale when beam search switches hypothesis parents.
    [[nodiscard]] bool needsGatheredBeamTokens() const
    {
        return mGuidedDecodingBackend == executor::GuidedDecodingConfig::GuidedDecodingBackend::kTRIE;
    }

private:
    executor::GuidedDecodingConfig::GuidedDecodingBackend mGuidedDecodingBackend;
    std::vector<std::shared_ptr<xgrammar::GrammarMatcher>> mXGrammarMatchers;
    std::shared_ptr<xgrammar::GrammarCompiler> mXGrammarCompiler;

    // Trie-based constraint handling (flat CSR trie; nodes are int32 indices, root = 0).
    // The device-resident path maintains a persistent trie node per (seqSlot, beam) and advances
    // it each step through the decoder's parent pointers, so beam reordering cannot desynchronize
    // the constraint (see mTrieNodeState). The host bitmask cache below is legacy (kXGRAMMAR-style
    // staging) retained only during Tier-3 bring-up.
    std::shared_ptr<GuidedTrie> mTrie;
    std::unordered_map<int32_t, std::vector<BitmaskT>> mTrieBitmaskCache;
    std::vector<BitmaskT> mEosOnlyBitmask; // fallback for off-trie beams: allow only EOS
    std::mutex mTrieCacheMutex;

    SizeType32 mMaxNumSequences;
    SizeType32 mMaxBeamWidth;
    SizeType32 mVocabSizePadded;
    SizeType32 mBitmaskSize; // CeilDiv(vocabSizePadded, 32)
    nvinfer1::DataType mLogitsDtype;

    // Bitmask row layout: one row per (seqSlot, beam): row = seqSlot * mMaxBeamWidth + beam.
    // The xgrammar backend keeps its per-request design and uses beam 0's row.
    TensorPtr mLogitsBitmask;           // [mMaxNumSequences * mMaxBeamWidth, mBitmaskSize]
    TensorPtr mLogitsBitmaskHost;       // [mMaxNumSequences * mMaxBeamWidth, mBitmaskSize]
    TensorPtr mLogitsBitmaskPtrVec;     // [mMaxNumSequences * mMaxBeamWidth]
    TensorPtr mLogitsBitmaskPtrVecHost; // [mMaxNumSequences * mMaxBeamWidth]
    TensorPtr mLogitsPtrVec;            // [mMaxNumSequences * mMaxBeamWidth]
    TensorPtr mLogitsPtrVecHost;        // [mMaxNumSequences * mMaxBeamWidth]

    // Device-resident per-beam TRIE state (Tier 3): persistent trie node per (seqSlot, beam),
    // double-buffered so a step can read each beam's node from its (old) parent while writing the
    // new node. -1 = off-trie / EOS-committed (EOS-only mask). Row = seqSlot * mMaxBeamWidth + beam.
    TensorPtr mTrieNodeState[2];  // each [mMaxNumSequences * mMaxBeamWidth], int32
    int mTrieNodeStatePrevIdx{0}; // which of the two buffers is "prev" for the current step
    // Per active (seqSlot, beam) row inputs to the advance+mask kernel (device + pinned host).
    TensorPtr mTrieRowSlot, mTrieRowSlotHost;       // [mMaxNumSequences * mMaxBeamWidth], int32
    TensorPtr mTrieRowBeam, mTrieRowBeamHost;       // [mMaxNumSequences * mMaxBeamWidth], int32
    TensorPtr mTrieRowLastPos, mTrieRowLastPosHost; // [mMaxNumSequences * mMaxBeamWidth], int32

    // BufferManager with a dedicated stream for async copy of buffers for guided decoding.
    runtime::BufferManager mCopyBufferManager;

    // Helper methods for trie
    void initTrieBuffers(runtime::BufferManager const& runtimeBufferManager);
    std::vector<BitmaskT> const& getTrieBitmask(int32_t node);
    void createTrieBitmask(int32_t node, std::vector<BitmaskT>& bitmask);
};

} // namespace tensorrt_llm::batch_manager
