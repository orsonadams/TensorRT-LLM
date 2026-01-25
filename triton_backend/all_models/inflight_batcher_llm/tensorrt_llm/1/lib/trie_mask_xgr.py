"""
xGR-Optimized Trie Mask LogitsPostProcessor

Based on techniques from xGR paper (https://arxiv.org/pdf/2512.11529):
- Pre-computed GPU bitmasks per trie node (lazy initialization)
- Batched processor support for reduced GIL contention
- CUDA stream-aware operations
- Memory-efficient caching with LRU eviction
- Sparse/dense hybrid storage strategy

Usage:
    from trie_mask_xgr import XGRTrieMaskProcessor, XGRBatchedProcessor
    
    processor = XGRTrieMaskProcessor(trie)
    # Register with TRT-LLM executor config
"""

from typing import Dict, List, Optional, Any, Tuple
from collections import OrderedDict
import torch

NEG_INF = float("-inf")


class BitmaskCache:
    """
    LRU cache for GPU bitmasks with memory management.
    
    xGR insight: Cache frequently-accessed node masks on GPU,
    evict least-recently-used to manage memory.
    """
    
    def __init__(self, max_size: int = 10000, vocab_size: int = 0):
        self.max_size = max_size
        self.vocab_size = vocab_size
        self._cache: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._device = None
    
    def get(self, node_id: int) -> Optional[torch.Tensor]:
        if node_id in self._cache:
            self._cache.move_to_end(node_id)
            return self._cache[node_id]
        return None
    
    def put(self, node_id: int, bitmask: torch.Tensor) -> None:
        if node_id in self._cache:
            self._cache.move_to_end(node_id)
            return
        
        if len(self._cache) >= self.max_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        
        self._cache[node_id] = bitmask
        self._device = bitmask.device
    
    def clear(self) -> None:
        self._cache.clear()
    
    def __len__(self) -> int:
        return len(self._cache)


class XGRTrieMaskProcessor:
    """
    xGR-optimized stateful logits post-processor for trie-based constrained decoding.
    
    Key optimizations:
    - O(1) trie traversal via stateful node tracking
    - Pre-computed GPU bitmasks with LRU caching
    - Boolean tensor masking (faster than index_select + scatter)
    - CUDA stream-aware for async operation
    """
    PROCESSOR_NAME = "trie_mask"

    def __init__(self, trie: Any, cache_size: int = 10000):
        self.trie = trie
        self._state: Dict[int, Tuple[int, Any]] = {}
        self._bitmask_cache = BitmaskCache(max_size=cache_size)
        self._vocab_size = 0
        self._root_bitmask: Optional[torch.Tensor] = None

    def _create_bitmask(self, allowed_ids: List[int], device: torch.device) -> torch.Tensor:
        """Create a boolean bitmask tensor on GPU."""
        bitmask = torch.zeros(self._vocab_size, dtype=torch.bool, device=device)
        if allowed_ids:
            indices = torch.tensor(allowed_ids, dtype=torch.long, device=device)
            bitmask.index_fill_(0, indices, True)
        return bitmask

    def _get_bitmask(self, node: Any, allowed_ids: List[int], device: torch.device) -> torch.Tensor:
        """Get or create cached bitmask for node."""
        node_id = id(node)
        
        cached = self._bitmask_cache.get(node_id)
        if cached is not None and cached.device == device:
            return cached
        
        bitmask = self._create_bitmask(allowed_ids, device)
        self._bitmask_cache.put(node_id, bitmask)
        return bitmask

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: int,
        client_id: Optional[int]
    ) -> None:
        """Apply trie mask to logits tensor."""
        if self._vocab_size == 0:
            self._vocab_size = logits.shape[-1]
        
        full_seq = token_ids[0] if token_ids else []
        
        if req_id not in self._state:
            self._state[req_id] = (len(full_seq), self.trie.root)
        
        input_len, current_node = self._state[req_id]
        
        seq_len = len(full_seq)
        if seq_len > input_len:
            last_token = full_seq[-1]
            children = getattr(current_node, 'children', None)
            if children and last_token in children:
                current_node = children[last_token]
                self._state[req_id] = (input_len, current_node)
            else:
                return
        
        children = getattr(current_node, 'children', None)
        if not children:
            return
        
        allowed_ids = list(children.keys())
        if not allowed_ids:
            return

        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None
        with torch.cuda.stream(stream):
            bitmask = self._get_bitmask(current_node, allowed_ids, logits.device)
            logits.masked_fill_(~bitmask, NEG_INF)

    def cleanup_request(self, req_id: int) -> None:
        self._state.pop(req_id, None)


class XGRBatchedProcessor:
    """
    Batched version of xGR processor for better throughput.
    
    xGR insight: Process multiple requests in single callback to:
    - Reduce Python GIL contention
    - Amortize kernel launch overhead
    - Enable potential GPU parallelism
    """
    PROCESSOR_NAME = "trie_mask_batched"

    def __init__(self, trie: Any, cache_size: int = 10000):
        self.trie = trie
        self._state: Dict[int, Tuple[int, Any]] = {}
        self._bitmask_cache = BitmaskCache(max_size=cache_size)
        self._vocab_size = 0

    def _create_bitmask(self, allowed_ids: List[int], device: torch.device) -> torch.Tensor:
        bitmask = torch.zeros(self._vocab_size, dtype=torch.bool, device=device)
        if allowed_ids:
            indices = torch.tensor(allowed_ids, dtype=torch.long, device=device)
            bitmask.index_fill_(0, indices, True)
        return bitmask

    def _get_bitmask(self, node: Any, allowed_ids: List[int], device: torch.device) -> torch.Tensor:
        node_id = id(node)
        cached = self._bitmask_cache.get(node_id)
        if cached is not None and cached.device == device:
            return cached
        bitmask = self._create_bitmask(allowed_ids, device)
        self._bitmask_cache.put(node_id, bitmask)
        return bitmask

    def _advance_state(self, req_id: int, token_ids: List[List[int]]) -> Tuple[Any, List[int]]:
        """Advance trie state and return current node + allowed tokens."""
        full_seq = token_ids[0] if token_ids else []
        
        if req_id not in self._state:
            self._state[req_id] = (len(full_seq), self.trie.root)
        
        input_len, current_node = self._state[req_id]
        
        if len(full_seq) > input_len:
            last_token = full_seq[-1]
            children = getattr(current_node, 'children', None)
            if children and last_token in children:
                current_node = children[last_token]
                self._state[req_id] = (input_len, current_node)
            else:
                return None, []
        
        children = getattr(current_node, 'children', None)
        if not children:
            return None, []
        
        return current_node, list(children.keys())

    def __call__(
        self,
        req_ids_batch: List[int],
        logits_batch: List[torch.Tensor],
        ids_batch: List[List[List[int]]],
        stream_ptr: int,
        client_ids_batch: List[Optional[int]]
    ) -> None:
        """Process batch of requests."""
        if not logits_batch:
            return
        
        if self._vocab_size == 0:
            self._vocab_size = logits_batch[0].shape[-1]
        
        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None
        
        with torch.cuda.stream(stream):
            for req_id, logits, token_ids in zip(req_ids_batch, logits_batch, ids_batch):
                node, allowed_ids = self._advance_state(req_id, token_ids)
                if node is None or not allowed_ids:
                    continue
                
                bitmask = self._get_bitmask(node, allowed_ids, logits.device)
                logits.masked_fill_(~bitmask, NEG_INF)

    def cleanup_request(self, req_id: int) -> None:
        self._state.pop(req_id, None)


class XGRPrecomputedProcessor:
    """
    Processor variant with pre-computed bitmasks for all reachable nodes.
    
    xGR insight from Section 6.1:
    - For first decode step: use dense pre-computed masks
    - For later steps: masks are smaller, can compute on demand
    
    Trade-off: Higher memory usage, but zero mask computation latency.
    Best for small-to-medium tries where memory is not constrained.
    """
    PROCESSOR_NAME = "trie_mask_precomputed"

    def __init__(self, trie: Any, vocab_size: int, device: str = "cuda"):
        self.trie = trie
        self.vocab_size = vocab_size
        self.device = torch.device(device)
        self._state: Dict[int, Tuple[int, Any]] = {}
        self._bitmasks: Dict[int, torch.Tensor] = {}
        self._precompute_masks()

    def _precompute_masks(self) -> None:
        """Pre-compute bitmasks for all nodes (BFS traversal)."""
        from collections import deque
        
        queue = deque([self.trie.root])
        visited = set()
        
        while queue:
            node = queue.popleft()
            node_id = id(node)
            
            if node_id in visited:
                continue
            visited.add(node_id)
            
            children = getattr(node, 'children', None)
            if children:
                allowed_ids = list(children.keys())
                bitmask = torch.zeros(self.vocab_size, dtype=torch.bool, device=self.device)
                if allowed_ids:
                    indices = torch.tensor(allowed_ids, dtype=torch.long, device=self.device)
                    bitmask.index_fill_(0, indices, True)
                self._bitmasks[node_id] = bitmask
                
                for child in children.values():
                    queue.append(child)

    def __call__(
        self,
        req_id: int,
        logits: torch.Tensor,
        token_ids: List[List[int]],
        stream_ptr: int,
        client_id: Optional[int]
    ) -> None:
        full_seq = token_ids[0] if token_ids else []
        
        if req_id not in self._state:
            self._state[req_id] = (len(full_seq), self.trie.root)
        
        input_len, current_node = self._state[req_id]
        
        if len(full_seq) > input_len:
            last_token = full_seq[-1]
            children = getattr(current_node, 'children', None)
            if children and last_token in children:
                current_node = children[last_token]
                self._state[req_id] = (input_len, current_node)
            else:
                return
        
        node_id = id(current_node)
        bitmask = self._bitmasks.get(node_id)
        if bitmask is None:
            return

        stream = torch.cuda.ExternalStream(stream_ptr) if stream_ptr else None
        with torch.cuda.stream(stream):
            if bitmask.device != logits.device:
                bitmask = bitmask.to(logits.device)
            logits.masked_fill_(~bitmask, NEG_INF)

    def cleanup_request(self, req_id: int) -> None:
        self._state.pop(req_id, None)


def create_processor(
    trie: Any,
    mode: str = "cached",
    cache_size: int = 10000,
    vocab_size: int = 0,
    device: str = "cuda"
) -> Any:
    """
    Factory function to create the appropriate processor.
    
    Args:
        trie: Trie instance with .root and node.children attributes
        mode: "cached" (default), "batched", or "precomputed"
        cache_size: Max cached bitmasks for cached/batched modes
        vocab_size: Required for precomputed mode
        device: GPU device for precomputed mode
    
    Returns:
        Processor instance
    """
    if mode == "cached":
        return XGRTrieMaskProcessor(trie, cache_size=cache_size)
    elif mode == "batched":
        return XGRBatchedProcessor(trie, cache_size=cache_size)
    elif mode == "precomputed":
        if vocab_size <= 0:
            raise ValueError("vocab_size required for precomputed mode")
        return XGRPrecomputedProcessor(trie, vocab_size, device)
    else:
        raise ValueError(f"Unknown mode: {mode}")
