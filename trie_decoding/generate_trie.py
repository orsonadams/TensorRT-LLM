#!/usr/bin/env python3
"""
Generate a large trie for constrained decoding testing.

Usage:
    python generate_trie.py --output trie.pkl --nodes 120000000
    python generate_trie.py --output trie.pkl --nodes 120000000 --vocab-size 50257

For 120M nodes, expect:
    - ~10-30 GB RAM during generation
    - ~2-8 GB pickle file (depends on structure)
    - 10-30 minutes generation time
"""

import argparse
import pickle
import random
import sys
import time
from typing import List, Optional

# Import from shared module - this ensures pickle stores the correct module path
from trie import Trie, TrieNode, CompactTrie


def generate_random_sequences(
    target_nodes: int,
    vocab_size: int,
    min_length: int = 3,
    max_length: int = 50,
    seed: int = 42
) -> Trie:
    """Generate random token sequences until we hit target node count."""
    random.seed(seed)
    trie = Trie()
    
    start_time = time.time()
    last_report = start_time
    
    print(f"Generating trie with target {target_nodes:,} nodes...")
    print(f"Vocab size: {vocab_size:,}, Sequence length: {min_length}-{max_length}")
    
    while trie.node_count < target_nodes:
        length = random.randint(min_length, max_length)
        sequence = [random.randint(0, vocab_size - 1) for _ in range(length)]
        trie.insert(sequence)
        
        now = time.time()
        if now - last_report >= 5.0:
            elapsed = now - start_time
            rate = trie.node_count / elapsed
            remaining = (target_nodes - trie.node_count) / rate if rate > 0 else 0
            print(f"  Nodes: {trie.node_count:,} / {target_nodes:,} "
                  f"({100*trie.node_count/target_nodes:.1f}%) | "
                  f"Sequences: {trie.sequence_count:,} | "
                  f"Rate: {rate:,.0f} nodes/sec | "
                  f"ETA: {remaining/60:.1f} min")
            last_report = now
    
    elapsed = time.time() - start_time
    print(f"\nGeneration complete!")
    print(f"  Total nodes: {trie.node_count:,}")
    print(f"  Total sequences: {trie.sequence_count:,}")
    print(f"  Time: {elapsed:.1f} seconds")
    
    return trie


def generate_realistic_sequences(
    target_nodes: int,
    vocab_size: int,
    common_prefixes: int = 10000,
    seed: int = 42
) -> Trie:
    """
    Generate sequences that simulate realistic autocomplete patterns:
    - Many sequences share common prefixes (like real text)
    - Zipf-like distribution of token frequencies
    - Variable branching factors
    """
    random.seed(seed)
    trie = Trie()
    
    start_time = time.time()
    last_report = start_time
    
    print(f"Generating realistic trie with target {target_nodes:,} nodes...")
    
    # Generate common prefix patterns
    print("  Creating common prefix patterns...")
    prefixes = []
    for _ in range(common_prefixes):
        length = random.randint(2, 8)
        # Use zipf-like distribution for tokens (some tokens are more common)
        prefix = [int(random.paretovariate(1.5)) % vocab_size for _ in range(length)]
        prefixes.append(prefix)
    
    # Generate sequences extending from prefixes
    while trie.node_count < target_nodes:
        # 70% chance to extend an existing prefix
        if prefixes and random.random() < 0.7:
            prefix = random.choice(prefixes)
            suffix_len = random.randint(1, 30)
            suffix = [int(random.paretovariate(1.5)) % vocab_size for _ in range(suffix_len)]
            sequence = prefix + suffix
        else:
            # Random sequence
            length = random.randint(5, 40)
            sequence = [int(random.paretovariate(1.5)) % vocab_size for _ in range(length)]
        
        trie.insert(sequence)
        
        # Occasionally add the sequence as a new prefix
        if random.random() < 0.01:
            prefixes.append(sequence[:random.randint(2, min(8, len(sequence)))])
        
        now = time.time()
        if now - last_report >= 5.0:
            elapsed = now - start_time
            rate = trie.node_count / elapsed
            remaining = (target_nodes - trie.node_count) / rate if rate > 0 else 0
            print(f"  Nodes: {trie.node_count:,} / {target_nodes:,} "
                  f"({100*trie.node_count/target_nodes:.1f}%) | "
                  f"Sequences: {trie.sequence_count:,} | "
                  f"Rate: {rate:,.0f} nodes/sec | "
                  f"ETA: {remaining/60:.1f} min")
            last_report = now
    
    elapsed = time.time() - start_time
    print(f"\nGeneration complete!")
    print(f"  Total nodes: {trie.node_count:,}")
    print(f"  Total sequences: {trie.sequence_count:,}")
    print(f"  Unique prefixes: {len(prefixes):,}")
    print(f"  Time: {elapsed:.1f} seconds")
    
    return trie


def analyze_trie(trie: Trie, sample_size: int = 1000):
    """Print statistics about the trie structure."""
    print("\nTrie Analysis:")
    print(f"  Total nodes: {trie.node_count:,}")
    print(f"  Total sequences: {trie.sequence_count:,}")
    
    # Sample branching factors
    branching_factors = []
    depths = []
    
    def sample_node(node, depth=0):
        if len(branching_factors) >= sample_size:
            return
        branching_factors.append(len(node.children))
        depths.append(depth)
        if node.children:
            child = random.choice(list(node.children.values()))
            sample_node(child, depth + 1)
    
    for _ in range(min(100, sample_size)):
        sample_node(trie.root)
    
    if branching_factors:
        avg_branching = sum(branching_factors) / len(branching_factors)
        max_branching = max(branching_factors)
        avg_depth = sum(depths) / len(depths)
        max_depth = max(depths)
        print(f"  Avg branching factor: {avg_branching:.2f}")
        print(f"  Max branching factor: {max_branching}")
        print(f"  Avg sampled depth: {avg_depth:.1f}")
        print(f"  Max sampled depth: {max_depth}")


def main():
    parser = argparse.ArgumentParser(description="Generate a large trie for testing")
    parser.add_argument("--output", "-o", type=str, default="trie.pkl",
                        help="Output pickle file path")
    parser.add_argument("--nodes", "-n", type=int, default=120_000_000,
                        help="Target number of nodes (default: 120M)")
    parser.add_argument("--vocab-size", "-v", type=int, default=50257,
                        help="Vocabulary size (default: 50257 for GPT-2)")
    parser.add_argument("--realistic", "-r", action="store_true",
                        help="Use realistic distribution (shared prefixes)")
    parser.add_argument("--seed", "-s", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--analyze", "-a", action="store_true",
                        help="Analyze trie after generation")
    parser.add_argument("--protocol", "-p", type=int, default=4,
                        help="Pickle protocol (4 for Python 3.4+, 5 for 3.8+)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Trie Generator for Constrained Decoding")
    print("=" * 60)
    
    # Check memory
    try:
        import psutil
        mem = psutil.virtual_memory()
        print(f"\nSystem memory: {mem.total / 1e9:.1f} GB total, {mem.available / 1e9:.1f} GB available")
        
        # Rough estimate: ~100-200 bytes per node
        estimated_mem = args.nodes * 150 / 1e9
        print(f"Estimated memory needed: ~{estimated_mem:.1f} GB")
        
        if estimated_mem > mem.available / 1e9 * 0.8:
            print("\nWARNING: This may exceed available memory!")
            response = input("Continue anyway? [y/N] ")
            if response.lower() != 'y':
                sys.exit(1)
    except ImportError:
        print("\n(Install psutil for memory estimates: pip install psutil)")
    
    print()
    
    # Generate trie
    if args.realistic:
        trie = generate_realistic_sequences(
            target_nodes=args.nodes,
            vocab_size=args.vocab_size,
            seed=args.seed
        )
    else:
        trie = generate_random_sequences(
            target_nodes=args.nodes,
            vocab_size=args.vocab_size,
            seed=args.seed
        )
    
    if args.analyze:
        analyze_trie(trie)
    
    # Save to pickle
    print(f"\nSaving to {args.output}...")
    start_time = time.time()
    
    with open(args.output, 'wb') as f:
        pickle.dump(trie, f, protocol=args.protocol)
    
    elapsed = time.time() - start_time
    import os
    file_size = os.path.getsize(args.output)
    print(f"Saved! File size: {file_size / 1e9:.2f} GB, Time: {elapsed:.1f} seconds")
    
    # Verify
    print("\nVerifying load...")
    start_time = time.time()
    with open(args.output, 'rb') as f:
        loaded = pickle.load(f)
    elapsed = time.time() - start_time
    print(f"Load time: {elapsed:.1f} seconds")
    print(f"Loaded node count: {loaded.node_count:,}")
    
    # Quick functionality test
    test_seq = [random.randint(0, args.vocab_size - 1) for _ in range(3)]
    allowed = loaded.allowed_next(test_seq)
    print(f"Test allowed_next({test_seq}): {len(allowed)} tokens allowed")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

