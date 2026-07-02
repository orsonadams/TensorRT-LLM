#!/usr/bin/env python3
"""
Convert pickle trie to C++ binary format.

Usage:
    python convert_trie_to_binary.py input.pkl output.bin

Binary format (matching C++ GuidedDecoder::Trie::loadFromBinary):
    - Magic: uint32 (0x54524945 = 'TRIE')
    - numNodes: uint32
    - For each node (indexed 0 to numNodes-1):
        - numChildren: uint32
        - isEnd: uint8
        - For each child:
            - tokenId: uint32
            - childIdx: uint32
"""

import argparse
import pickle
import struct
import sys
from pathlib import Path
from collections import deque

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
    """Save trie in C++ compatible binary format (flat indexed structure).

    Header: MAGIC(u32), numNodes(u32), eosTokenId(i32). The C++ CSR loader allows
    eos_token_id at terminal (is_terminal) nodes, so sequences should NOT append EOS
    themselves — insert the raw code sequence and let the leaf's is_terminal carry it.
    """
    MAGIC = 0x54524945  # "TRIE"

    nodes, node_to_idx = collect_nodes_bfs(trie.root)
    num_nodes = len(nodes)

    with open(path, 'wb') as f:
        # Header
        f.write(struct.pack('I', MAGIC))
        f.write(struct.pack('I', num_nodes))
        f.write(struct.pack('i', eos_token_id))

        # Write each node
        for node in nodes:
            num_children = len(node.children)
            is_end = 1 if getattr(node, 'is_terminal', False) else 0
            
            f.write(struct.pack('I', num_children))
            f.write(struct.pack('B', is_end))
            
            for token_id, child in node.children.items():
                child_idx = node_to_idx[child]
                f.write(struct.pack('I', token_id))
                f.write(struct.pack('I', child_idx))
    
    print(f"Saved binary trie: {num_nodes} nodes to {path}")


def verify_binary_trie(path: str) -> bool:
    """Verify the binary trie file is valid."""
    MAGIC = 0x54524945
    
    with open(path, 'rb') as f:
        magic = struct.unpack('I', f.read(4))[0]
        if magic != MAGIC:
            print(f"Error: Invalid magic number: {hex(magic)} (expected {hex(MAGIC)})")
            return False
        
        num_nodes = struct.unpack('I', f.read(4))[0]
        eos_token_id = struct.unpack('i', f.read(4))[0]
        print(f"Binary trie has {num_nodes} nodes, eos_token_id={eos_token_id}")
        
        total_children = 0
        for i in range(num_nodes):
            num_children = struct.unpack('I', f.read(4))[0]
            is_end = struct.unpack('B', f.read(1))[0]
            total_children += num_children
            
            for _ in range(num_children):
                token_id = struct.unpack('I', f.read(4))[0]
                child_idx = struct.unpack('I', f.read(4))[0]
                if child_idx >= num_nodes:
                    print(f"Error: Invalid child index {child_idx} at node {i}")
                    return False
        
        remaining = f.read()
        if remaining:
            print(f"Warning: {len(remaining)} extra bytes at end of file")
        
        print(f"Verification passed: {num_nodes} nodes, {total_children} child links")
        return True


def convert_pickle_to_binary(pickle_path: str, binary_path: str):
    """Convert pickle trie to binary format."""
    print(f"Loading pickle trie from {pickle_path}...")
    
    with open(pickle_path, 'rb') as f:
        trie = pickle.load(f)
    
    node_count = getattr(trie, 'node_count', 'unknown')
    print(f"Loaded trie with {node_count} nodes")
    print(f"Saving to binary format at {binary_path}...")
    
    save_trie_binary(trie, binary_path)


def main():
    parser = argparse.ArgumentParser(
        description='Convert pickle trie to C++ binary format'
    )
    parser.add_argument('input', help='Input pickle file (.pkl)')
    parser.add_argument('output', help='Output binary file (.bin)')
    parser.add_argument('--verify', action='store_true',
                        help='Verify output after conversion')
    args = parser.parse_args()
    
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    convert_pickle_to_binary(args.input, args.output)
    
    if args.verify:
        print("\nVerifying binary file...")
        if not verify_binary_trie(args.output):
            sys.exit(1)
    
    print("Done!")


if __name__ == '__main__':
    main()

