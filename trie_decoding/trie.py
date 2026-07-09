"""
Trie data structures for constrained decoding.

This module is the single source of truth for Trie classes.
Import from here in both:
  - generate_trie.py (for creating tries)
  - Triton's trie_loader.py (for loading tries)
"""

from typing import Dict, List, Set


class TrieNode:
    """Memory-efficient trie node using __slots__."""
    __slots__ = ['children', 'is_terminal']
    
    def __init__(self):
        self.children: Dict[int, 'TrieNode'] = {}
        self.is_terminal: bool = False


class Trie:
    """
    Memory-efficient trie for constrained decoding.
    
    Interface:
        - allowed_next(sequence: List[int]) -> List[int]
        - insert(sequence: List[int]) -> int
        - contains_prefix(sequence: List[int]) -> bool
    """
    
    def __init__(self):
        self.root = TrieNode()
        self.node_count = 1
        self.sequence_count = 0
    
    def insert(self, sequence: List[int]) -> int:
        """Insert a token sequence, return number of new nodes created."""
        node = self.root
        new_nodes = 0
        for token in sequence:
            if token not in node.children:
                node.children[token] = TrieNode()
                new_nodes += 1
                self.node_count += 1
            node = node.children[token]
        node.is_terminal = True
        self.sequence_count += 1
        return new_nodes
    
    def allowed_next(self, sequence: List[int]) -> List[int]:
        """Return list of valid next token IDs given sequence prefix."""
        node = self.root
        for token in sequence:
            if token not in node.children:
                return []
            node = node.children[token]
        return list(node.children.keys())
    
    def contains_prefix(self, sequence: List[int]) -> bool:
        """Check if sequence is a valid prefix in the trie."""
        node = self.root
        for token in sequence:
            if token not in node.children:
                return False
            node = node.children[token]
        return True


class CompactTrie:
    """
    More memory-efficient trie using arrays instead of dicts.
    Better for very large tries but slightly slower lookup.
    """
    
    def __init__(self):
        self.nodes: List[Dict[int, int]] = [{}]  # node_id -> {token: child_node_id}
        self.terminals: Set[int] = set()
        self.root = 0
    
    @property
    def node_count(self):
        return len(self.nodes)
    
    def insert(self, sequence: List[int]) -> int:
        node_id = 0
        new_nodes = 0
        for token in sequence:
            if token not in self.nodes[node_id]:
                new_id = len(self.nodes)
                self.nodes.append({})
                self.nodes[node_id][token] = new_id
                new_nodes += 1
            node_id = self.nodes[node_id][token]
        self.terminals.add(node_id)
        return new_nodes
    
    def allowed_next(self, sequence: List[int]) -> List[int]:
        node_id = 0
        for token in sequence:
            if token not in self.nodes[node_id]:
                return []
            node_id = self.nodes[node_id][token]
        return list(self.nodes[node_id].keys())

