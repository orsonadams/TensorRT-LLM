from typing import List, Optional, Dict, Any
import torch
import triton_python_backend_utils as pb_utils

NEG_INF = float("-inf")


class TrieMaskLogitsPostProcessor:
    """
    High-performance stateful logits post-processor for trie-based constrained decoding.
    
    Optimizations:
    - O(1) trie traversal (tracks current node per request)
    - Caches GPU tensors for frequently-used nodes
    - Minimal tensor operations
    """
    PROCESSOR_NAME = "trie_mask"

    def __init__(self, trie: Any):
        self.trie = trie
        # Per-request state: (input_length, current_trie_node)
        self._state: Dict[int, tuple] = {}
        # Cache: node_id -> (allowed_tensor, device)
        self._tensor_cache: Dict[int, torch.Tensor] = {}
        self._cache_max_size = 10000

    def _get_allowed_tensor(self, node, allowed_ids: List[int], device) -> torch.Tensor:
        """Get or create cached tensor for allowed token IDs."""
        node_id = id(node)
        cache_key = (node_id, device.index if hasattr(device, 'index') else 0)
        
        if cache_key not in self._tensor_cache:
            if len(self._tensor_cache) < self._cache_max_size:
                self._tensor_cache[cache_key] = torch.tensor(
                    allowed_ids, device=device, dtype=torch.int64
                )
        
        cached = self._tensor_cache.get(cache_key)
        if cached is not None and cached.device == device:
            return cached
        
        # Fallback: create tensor (not cached)
        return torch.tensor(allowed_ids, device=device, dtype=torch.int64)

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: int,
        client_id: Optional[int]
    ) -> None:
        full_seq = token_ids[0] if token_ids else []
        
        # Initialize state on first call
        if req_id not in self._state:
            self._state[req_id] = (len(full_seq), self.trie.root)
        
        input_len, current_node = self._state[req_id]
        
        # Advance node if we have new generated tokens
        seq_len = len(full_seq)
        if seq_len > input_len:
            last_token = full_seq[-1]
            children = getattr(current_node, 'children', None)
            if children and last_token in children:
                current_node = children[last_token]
                self._state[req_id] = (input_len, current_node)
            else:
                return  # Off trie, no constraints
        
        # Get allowed tokens
        children = getattr(current_node, 'children', None)
        if not children:
            return
        
        allowed_ids = list(children.keys())
        if not allowed_ids:
            return

        # Apply mask with cached tensor
        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None
        with torch.cuda.stream(stream):
            allowed = self._get_allowed_tensor(current_node, allowed_ids, logits.device)
            # More efficient: gather, fill, scatter
            kept = logits.index_select(-1, allowed)
            logits.fill_(NEG_INF)
            logits.scatter_(-1, allowed.unsqueeze(0).expand_as(kept), kept)

    def cleanup_request(self, req_id: int) -> None:
        self._state.pop(req_id, None)


class StatefulTrieMaskProcessor:
    """
    Stateful version that tracks trie position per request for O(1) transitions.
    
    Use this for large tries where re-traversing from root each step is expensive.
    Requires trie nodes to have a .children dict and .allowed_tokens property.
    """
    PROCESSOR_NAME = "trie_mask_stateful"

    def __init__(self, trie: Any):
        self.trie = trie
        self._node_state: Dict[int, Any] = {}

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: int,
        client_id: Optional[int]
    ) -> None:
        if req_id not in self._node_state:
            self._node_state[req_id] = self.trie.root

        current_node = self._node_state[req_id]
        seq = token_ids[0] if token_ids else []

        if seq:
            last_token = seq[-1]
            if hasattr(current_node, 'children') and last_token in current_node.children:
                current_node = current_node.children[last_token]
                self._node_state[req_id] = current_node
            else:
                self._node_state[req_id] = self.trie.root
                current_node = self.trie.root

        if hasattr(current_node, 'allowed_tokens'):
            allowed_ids = current_node.allowed_tokens
        elif hasattr(current_node, 'children'):
            allowed_ids = list(current_node.children.keys())
        else:
            return

        if not allowed_ids:
            return

        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None

        with torch.cuda.stream(stream):
            allowed = torch.tensor(allowed_ids, device=logits.device, dtype=torch.int64)
            kept_values = logits.index_select(dim=-1, index=allowed)
            logits.fill_(NEG_INF)
            logits.index_copy_(dim=-1, index=allowed, source=kept_values)

    def cleanup_request(self, req_id: int) -> None:
        self._node_state.pop(req_id, None)


class TrieMaskBatchedProcessor:
    """
    Batched version for better throughput with multiple concurrent requests.
    
    Use processor_batched instead of processor_map when you expect many
    simultaneous requests needing trie masking.
    """
    PROCESSOR_NAME = "trie_mask_batched"

    def __init__(self, trie: Any):
        self.trie = trie

    def __call__(
        self,
        req_ids_batch: List[int],
        logits_batch: List[torch.Tensor],
        ids_batch: List[List[List[int]]],
        stream_ptr: int,
        client_ids_batch: List[Optional[int]]
    ) -> None:
        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None

        with torch.cuda.stream(stream):
            for logits, token_ids in zip(logits_batch, ids_batch):
                seq = token_ids[0] if token_ids else []
                allowed_ids = self.trie.allowed_next(seq)

                if not allowed_ids:
                    continue

                allowed = torch.tensor(allowed_ids, device=logits.device, dtype=torch.int64)
                kept_values = logits.index_select(dim=-1, index=allowed)
                logits.fill_(NEG_INF)
                logits.index_copy_(dim=-1, index=allowed, source=kept_values)


# Import xGR-optimized processors
try:
    from trie_mask_xgr import XGRTrieMaskProcessor, XGRBatchedProcessor
except ImportError:
    # Fallback - create an alias
    XGRTrieMaskProcessor = TrieMaskLogitsPostProcessor
    XGRBatchedProcessor = TrieMaskBatchedProcessor
