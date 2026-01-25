"""
Trie loader for Triton inference server.

Handles loading pickled tries created by generate_trie.py.
Uses a custom unpickler to remap class references.
"""

import io
import os
import pickle
from typing import Any, Dict, List, Optional
import triton_python_backend_utils as pb_utils


# =============================================================================
# Trie classes - must match src/trie.py exactly for pickle compatibility
# =============================================================================

class TrieNode:
    """Memory-efficient trie node using __slots__."""
    __slots__ = ['children', 'is_terminal']
    
    def __init__(self):
        self.children: Dict[int, 'TrieNode'] = {}
        self.is_terminal: bool = False


class Trie:
    """Trie for constrained decoding."""
    
    def __init__(self):
        self.root = TrieNode()
        self.node_count = 1
        self.sequence_count = 0
    
    def allowed_next(self, sequence: List[int]) -> List[int]:
        """Return list of valid next token IDs given sequence prefix."""
        node = self.root
        for token in sequence:
            if token not in node.children:
                return []
            node = node.children[token]
        return list(node.children.keys())


class CompactTrie:
    """Array-based trie for very large tries."""
    
    def __init__(self):
        self.nodes: List[Dict[int, int]] = [{}]
        self.terminals = set()
        self.root = 0
    
    @property
    def node_count(self):
        return len(self.nodes)
    
    def allowed_next(self, sequence: List[int]) -> List[int]:
        node_id = 0
        for token in sequence:
            if token not in self.nodes[node_id]:
                return []
            node_id = self.nodes[node_id][token]
        return list(self.nodes[node_id].keys())


# =============================================================================
# Custom unpickler to remap classes from any module
# =============================================================================

class TrieUnpickler(pickle.Unpickler):
    """Unpickler that remaps Trie classes from any source module."""
    
    CLASS_MAP = {
        'Trie': Trie,
        'TrieNode': TrieNode,
        'CompactTrie': CompactTrie,
    }
    
    def find_class(self, module: str, name: str):
        if name in self.CLASS_MAP:
            return self.CLASS_MAP[name]
        return super().find_class(module, name)


# =============================================================================
# Placeholder trie (allows all tokens)
# =============================================================================

class PlaceholderTrie:
    """Placeholder that allows all tokens - used when no trie is loaded."""
    
    def __init__(self, vocab_size: int = 50257):
        self.vocab_size = vocab_size
        self.node_count = 1
    
    def allowed_next(self, sequence: List[int]) -> List[int]:
        return list(range(self.vocab_size))


# =============================================================================
# Public API
# =============================================================================

def load_trie(trie_path: Optional[str] = None, vocab_size: int = 50257) -> Any:
    """
    Load trie for constrained decoding.
    
    Args:
        trie_path: Path to .pkl file. Falls back to TRIE_PATH env var.
        vocab_size: Vocab size for placeholder trie.
    
    Returns:
        Trie with .allowed_next(sequence) -> List[int]
    """
    trie_path = trie_path or os.environ.get("TRIE_PATH")
    
    if not trie_path or not os.path.exists(trie_path):
        pb_utils.Logger.log_info("No trie path specified, using placeholder (allows all tokens)")
        return PlaceholderTrie(vocab_size)
    
    pb_utils.Logger.log_info(f"Loading trie from {trie_path}")
    try:
        with open(trie_path, 'rb') as f:
            trie = TrieUnpickler(f).load()
        pb_utils.Logger.log_info(f"Loaded trie with {trie.node_count:,} nodes")
        return trie
    except Exception as e:
        pb_utils.Logger.log_warn(f"Failed to load trie: {e}, using placeholder")
        return PlaceholderTrie(vocab_size)
