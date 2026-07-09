/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#pragma once

#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/runtime/common.h"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

//! @brief Device-resident per-beam TRIE advance + logits mask (one launch per decode step).
//!
//! For each active (request, beam) row the kernel:
//!   1. advances the persistent trie node: node[b] = child(nodeStatePrev[parent[b]], token[b]),
//!      where parent[b]/token[b] are read from the decoder's ungathered beam buffers at the
//!      single latest position (rowLastPos) -- the only position that is beam-aligned;
//!   2. builds that node's allowed-token set as a bitmask in shared memory from the flat CSR;
//!   3. sets every disallowed logit in the row to -inf.
//! rowLastPos < 0 marks a request's first generation step (node := root, no advance).
//! node == -1 (off-trie / EOS-committed / off-trie parent) masks everything except EOS.
struct TrieMaskParams
{
    // Per-row metadata (device), indexed by flattened active-row index [0, numRows).
    int32_t const* rowSlot;    //!< sequence slot of the row
    int32_t const* rowBeam;    //!< beam index of the row within its request
    int32_t const* rowLastPos; //!< latest committed-token position; <0 => init (root)

    // Decoder beam buffers (device), ungathered, shape [maxNumSequences, beamStride, seqStride].
    int32_t const* parentIds; //!< parent beam per (slot,beam,pos); may be null (beam width 1)
    int32_t const* ids;       //!< token id per (slot,beam,pos)

    // Persistent trie state (device), shape [maxNumSequences * beamStride], double-buffered.
    int32_t const* nodeStatePrev;
    int32_t* nodeStateCur;

    // Flat CSR trie (device).
    uint32_t const* childOffsets; //!< [numNodes+1]
    int32_t const* childTokens;   //!< [numEdges], token-sorted per node
    int32_t const* childNodes;    //!< [numEdges]
    uint8_t const* isEnd;         //!< [numNodes]

    int32_t eosTokenId;
    int32_t root;
    int32_t numRows;
    int32_t beamStride;      //!< maxBeamWidth (beam dim of the decoder buffers / nodeState)
    int32_t seqStride;       //!< max sequence length (step dim of the decoder buffers)
    int32_t vocabSizePadded; //!< logits row width
    int32_t bitmaskSize;     //!< ceilDiv(vocabSizePadded, 32); shared-mem words per block
};

//! @param logits device array [numRows] of pointers, one vocab row per active (request, beam).
template <typename T>
void invokeTrieAdvanceAndMask(T** logits, TrieMaskParams const& params, cudaStream_t stream);

} // namespace kernels

TRTLLM_NAMESPACE_END
