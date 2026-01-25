#!/usr/bin/env python3
"""
Test native C++ trie guided decoding through TRT-LLM executor API.

This demonstrates how to use the native kTRIE backend that was added
to TensorRT-LLM for efficient trie-based constrained decoding.
"""

import sys


def test_guided_decoding_config():
    """Test that GuidedDecodingConfig with TRIE backend is available."""
    try:
        from tensorrt_llm.bindings.executor import (
            GuidedDecodingConfig, ExecutorConfig
        )
        
        # Check TRIE backend is available
        trie_backend = GuidedDecodingConfig.GuidedDecodingBackend.TRIE
        print(f"TRIE backend available: {trie_backend}")
        
        # Create a GuidedDecodingConfig with TRIE backend
        trie_path = "/workspace/autosuggest_loadtest/output/trie/trie_1m.bin"
        config = GuidedDecodingConfig(
            backend=trie_backend,
            trie_path=trie_path
        )
        
        print(f"Created GuidedDecodingConfig:")
        print(f"  Backend: {config.backend}")
        print(f"  Trie path: {config.trie_path}")
        
        # Verify it can be set in ExecutorConfig
        exec_config = ExecutorConfig()
        exec_config.guided_decoding_config = config
        print(f"\nSuccessfully set guided_decoding_config in ExecutorConfig")
        
        retrieved = exec_config.guided_decoding_config
        if retrieved:
            print(f"Retrieved config - Backend: {retrieved.backend}, Path: {retrieved.trie_path}")
        
        return True
        
    except ImportError as e:
        print(f"Import error: {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def main():
    print("Testing Native C++ Trie Guided Decoding")
    print("=" * 50)
    
    if test_guided_decoding_config():
        print("\n[PASS] Native trie guided decoding bindings are working!")
        print("\nTo use in production:")
        print("1. Convert pickle trie to binary: python convert_trie_to_binary.py trie.pkl trie.bin")
        print("2. Configure ExecutorConfig with GuidedDecodingConfig(backend=TRIE, trie_path='...')")
        print("3. The C++ GuidedDecoder will handle constraint masking without Python callbacks")
    else:
        print("\n[FAIL] Could not initialize trie guided decoding")
        sys.exit(1)


if __name__ == '__main__':
    main()
