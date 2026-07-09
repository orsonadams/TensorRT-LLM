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

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/trieMask.h"

using namespace tensorrt_llm::common;

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{
namespace
{

int32_t constexpr kThreadsPerBlock = 256;

template <typename T>
__device__ inline T negativeInfinity()
{
    return -INFINITY;
}

template <>
__device__ inline half negativeInfinity<half>()
{
    return -CUDART_INF_FP16;
}

// Binary search `token` in the node's sorted child-token range; returns child node or -1.
// Bitwise identical to the host GuidedTrie::findChild.
__device__ inline int32_t findChildCsr(
    uint32_t const* __restrict__ childOffsets, int32_t const* __restrict__ childTokens,
    int32_t const* __restrict__ childNodes, int32_t node, int32_t token)
{
    uint32_t lo = childOffsets[node];
    uint32_t hi = childOffsets[node + 1];
    while (lo < hi)
    {
        uint32_t const mid = lo + (hi - lo) / 2;
        int32_t const t = childTokens[mid];
        if (t == token)
        {
            return childNodes[mid];
        }
        if (t < token)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return -1;
}

template <typename T>
__global__ void __launch_bounds__(kThreadsPerBlock) trieAdvanceAndMaskKernel(T** __restrict__ logits, TrieMaskParams p)
{
    int const row = blockIdx.x;
    int const slot = p.rowSlot[row];
    int const beam = p.rowBeam[row];
    int const lastPos = p.rowLastPos[row];

    // --- advance (thread 0 computes the node; broadcast via shared) ---
    __shared__ int32_t sNode;
    if (threadIdx.x == 0)
    {
        int32_t node;
        if (lastPos < 0)
        {
            node = p.root; // first generation step: start at the trie root
        }
        else
        {
            int64_t const base = (static_cast<int64_t>(slot) * p.beamStride + beam) * p.seqStride + lastPos;
            // Beam width 1 (or no beam search): parent is trivially the beam itself.
            int32_t const parent = (p.parentIds != nullptr) ? p.parentIds[base] : beam;
            int32_t const token = p.ids[base];
            int32_t prevNode = -1;
            if (parent >= 0 && parent < p.beamStride)
            {
                prevNode = p.nodeStatePrev[static_cast<int64_t>(slot) * p.beamStride + parent];
            }
            if (prevNode < 0 || token == p.eosTokenId)
            {
                node = -1; // off-trie parent or EOS committed: this beam is done (EOS-only mask)
            }
            else
            {
                node = findChildCsr(p.childOffsets, p.childTokens, p.childNodes, prevNode, token);
            }
        }
        p.nodeStateCur[static_cast<int64_t>(slot) * p.beamStride + beam] = node;
        sNode = node;
    }
    __syncthreads();
    int32_t const node = sNode;

    // --- build this node's allowed-token bitmask in shared memory ---
    extern __shared__ uint32_t sMask[];
    for (int i = threadIdx.x; i < p.bitmaskSize; i += blockDim.x)
    {
        sMask[i] = 0u;
    }
    __syncthreads();

    auto const setBit = [&](int32_t t)
    {
        if (t >= 0 && t < p.vocabSizePadded)
        {
            atomicOr(&sMask[t >> 5], 1u << (t & 31));
        }
    };

    if (node >= 0)
    {
        uint32_t const begin = p.childOffsets[node];
        uint32_t const end = p.childOffsets[node + 1];
        for (uint32_t e = begin + threadIdx.x; e < end; e += blockDim.x)
        {
            setBit(p.childTokens[e]);
        }
        // Terminal node also allows EOS so a completed valid sequence can end.
        if (threadIdx.x == 0 && p.isEnd[node] != 0)
        {
            setBit(p.eosTokenId);
        }
    }
    else if (threadIdx.x == 0)
    {
        // Off-trie / finished beam: allow only EOS (fail closed, no all -inf row).
        setBit(p.eosTokenId);
    }
    __syncthreads();

    // --- apply: -inf every disallowed logit in this row ---
    T* __restrict__ logitsRow = logits[row];
    T const negInf = negativeInfinity<T>();
    for (int t = threadIdx.x; t < p.vocabSizePadded; t += blockDim.x)
    {
        if (((sMask[t >> 5] >> (t & 31)) & 1u) == 0u)
        {
            logitsRow[t] = negInf;
        }
    }
}

} // namespace

template <typename T>
void invokeTrieAdvanceAndMask(T** logits, TrieMaskParams const& params, cudaStream_t stream)
{
    if (params.numRows <= 0)
    {
        return;
    }
    dim3 const grid(params.numRows);
    dim3 const block(kThreadsPerBlock);
    size_t const smemBytes = static_cast<size_t>(params.bitmaskSize) * sizeof(uint32_t);
    trieAdvanceAndMaskKernel<T><<<grid, block, smemBytes, stream>>>(logits, params);
    sync_check_cuda_error(stream);
}

template void invokeTrieAdvanceAndMask<float>(float**, TrieMaskParams const&, cudaStream_t);
template void invokeTrieAdvanceAndMask<half>(half**, TrieMaskParams const&, cudaStream_t);

} // namespace kernels

TRTLLM_NAMESPACE_END
