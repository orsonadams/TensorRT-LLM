#!/usr/bin/env python3
"""Convert a pickle trie to the C++ CSR binary format (v2).

v2 layout (matches C++ GuidedTrie::loadFromBinary):
    magic(u32=0x54524945 'TRIE'), version(u32=2), numNodes(u32), numEdges(u32), eos(i32),
    childOffsets(u32[numNodes+1]), childTokens(i32[numEdges], token-sorted per node),
    childNodes(i32[numEdges]), isEnd(u8[numNodes]).

Terminal (is_terminal) nodes carry EOS via the header eos token, so sequences should
NOT append EOS themselves. For the large gen_search trie use build_gensearch_trie.py
(vectorized, builds CSR directly from keys.u64); this dict-based path is for small tries.
"""

import argparse
import pickle
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def collect_nodes_bfs(root):
    """Collect all nodes using BFS and assign indices."""
    nodes = []
    node_to_idx = {}
    queue = deque([root])

    while queue:
        node = queue.popleft()
        if node in node_to_idx:
            continue
        idx = len(nodes)
        node_to_idx[node] = idx
        nodes.append(node)
        for child in node.children.values():
            if child not in node_to_idx:
                queue.append(child)

    return nodes, node_to_idx


def save_trie_binary(trie, path: str, eos_token_id: int = -1):
    """Serialize a Trie to the native CSR binary format (v2)."""
    MAGIC = 0x54524945  # "TRIE"
    nodes, node_to_idx = collect_nodes_bfs(trie.root)
    num_nodes = len(nodes)

    child_offsets = np.zeros(num_nodes + 1, dtype=np.uint32)
    child_tokens = []
    child_nodes = []
    is_end = np.zeros(num_nodes, dtype=np.uint8)
    for i, node in enumerate(nodes):
        is_end[i] = 1 if getattr(node, 'is_terminal', False) else 0
        for token_id, child in sorted(node.children.items()):  # token-sorted for binary search
            child_tokens.append(token_id)
            child_nodes.append(node_to_idx[child])
        child_offsets[i + 1] = len(child_tokens)
    num_edges = len(child_tokens)

    with open(path, 'wb') as f:
        f.write(struct.pack('IIIIi', MAGIC, 2, num_nodes, num_edges, eos_token_id))
        child_offsets.tofile(f)
        np.asarray(child_tokens, dtype=np.int32).tofile(f)
        np.asarray(child_nodes, dtype=np.int32).tofile(f)
        is_end.tofile(f)

    print(f"Saved CSR trie: {num_nodes} nodes, {num_edges} edges, eos={eos_token_id} to {path}")


def verify_binary_trie(path: str) -> bool:
    """Verify the CSR binary trie file is valid."""
    with open(path, 'rb') as f:
        magic, version, num_nodes, num_edges, eos = struct.unpack('IIIIi', f.read(20))
        if magic != 0x54524945:
            print(f"Error: Invalid magic number: {hex(magic)}")
            return False
        if version != 2:
            print(f"Error: Unsupported version {version} (expected 2)")
            return False
        offsets = np.frombuffer(f.read(4 * (num_nodes + 1)), dtype=np.uint32)
        tokens = np.frombuffer(f.read(4 * num_edges), dtype=np.int32)
        child_nodes = np.frombuffer(f.read(4 * num_edges), dtype=np.int32)
        is_end = np.frombuffer(f.read(num_nodes), dtype=np.uint8)

    if len(offsets) != num_nodes + 1 or offsets[-1] != num_edges:
        print("Error: childOffsets inconsistent with numEdges")
        return False
    if num_edges and int(child_nodes.max()) >= num_nodes:
        print("Error: child index out of range")
        return False
    print(f"Verification passed: {num_nodes} nodes, {num_edges} edges, eos={eos}, "
          f"terminal nodes={int(is_end.sum())}")
    return True


def convert_pickle_to_binary(pickle_path: str, binary_path: str, eos_token_id: int = -1):
    """Convert pickle trie to binary format."""
    print(f"Loading pickle trie from {pickle_path}...")
    with open(pickle_path, 'rb') as f:
        trie = pickle.load(f)

    node_count = getattr(trie, 'node_count', 'unknown')
    print(f"Loaded trie with {node_count} nodes")
    print(f"Saving to CSR binary format at {binary_path}...")
    save_trie_binary(trie, binary_path, eos_token_id)


def main():
    parser = argparse.ArgumentParser(description='Convert pickle trie to C++ CSR binary format (v2)')
    parser.add_argument('input', help='Input pickle file (.pkl)')
    parser.add_argument('output', help='Output binary file (.bin)')
    parser.add_argument('--eos', type=int, default=-1, help='EOS token id allowed at terminal nodes')
    parser.add_argument('--verify', action='store_true', help='Verify output after conversion')
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    convert_pickle_to_binary(args.input, args.output, args.eos)

    if args.verify:
        print("\nVerifying binary file...")
        if not verify_binary_trie(args.output):
            sys.exit(1)

    print("Done!")


if __name__ == '__main__':
    main()
