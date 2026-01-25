# Native C++ Trie Decoding for TensorRT-LLM

This fork adds native C++ trie-based constrained decoding to TensorRT-LLM, enabling efficient generative recommendation systems with beam search.

## Overview

Generative recommendation systems use LLMs with constrained decoding to generate valid item IDs from a predefined vocabulary (stored as a trie). Traditional approaches using Python callbacks incur ~40ms overhead per generation step, severely limiting throughput.

This implementation integrates trie constraint masking directly into TensorRT-LLM's C++ inference pipeline, eliminating Python callback overhead.

### Key Features

- **Native C++ trie loading and traversal** - Binary trie format loaded directly in C++
- **Integrated with GuidedDecoder** - Uses TRT-LLM's existing guided decoding infrastructure
- **O(1) token constraint checking** - Pre-computed bitmasks cached per trie node
- **No Python callback overhead** - All masking happens in C++
- **Compatible with beam search** - Works with any beam width

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        TensorRT-LLM                              │
│  ┌─────────────────┐    ┌────────────────────────────────────┐  │
│  │   Executor      │───▶│    GuidedDecoder (kTRIE backend)   │  │
│  │                 │    │  ┌─────────────────────────────────┐│  │
│  │ GuidedDecoding  │    │  │  GuidedTrie                    ││  │
│  │ Config (TRIE)   │    │  │  - loadFromBinary()            ││  │
│  │                 │    │  │  - getRoot()                   ││  │
│  │ trie_path: ...  │    │  │  - GuidedTrieNode traversal    ││  │
│  └─────────────────┘    │  └─────────────────────────────────┘│  │
│                         │  ┌─────────────────────────────────┐│  │
│                         │  │  Bitmask Cache (LRU)           ││  │
│                         │  │  - O(1) mask lookup            ││  │
│                         │  │  - Pre-computed per node       ││  │
│                         │  └─────────────────────────────────┘│  │
│                         │                                      │  │
│                         │  invokeLogitsBitmask() ◄────────────┘  │
│                         └────────────────────────────────────────┘
└─────────────────────────────────────────────────────────────────┘
```

## Files Modified

### Core C++ Changes

| File | Description |
|------|-------------|
| `cpp/include/tensorrt_llm/executor/executor.h` | Added `kTRIE` to `GuidedDecodingBackend` enum, added `triePath` parameter |
| `cpp/tensorrt_llm/executor/guidedDecodingConfig.cpp` | Implemented `triePath` getter/setter and validation |
| `cpp/include/tensorrt_llm/batch_manager/guidedDecoder.h` | Added `GuidedTrie`, `GuidedTrieNode` forward declarations and member variables |
| `cpp/tensorrt_llm/batch_manager/guidedDecoder.cpp` | Implemented `GuidedTrie` class with binary loading, bitmask caching, and constraint application |
| `cpp/tensorrt_llm/nanobind/executor/executorConfig.cpp` | Exposed `TRIE` backend and `trie_path` to Python via nanobind |
| `cpp/tensorrt_llm/pybind/executor/executorConfig.cpp` | Exposed `TRIE` backend and `trie_path` to Python via pybind11 |

### Triton Backend Changes

| File | Description |
|------|-------------|
| `triton_backend/all_models/inflight_batcher_llm/tensorrt_llm/1/model.py` | Added native TRIE backend configuration |
| `triton_backend/all_models/inflight_batcher_llm/tensorrt_llm/config.pbtxt` | Added `trie_path` and `enable_trie_mask` parameters |

## Binary Trie Format

The C++ implementation expects a specific binary format:

```
Header:
  - Magic number: uint32 (0x54524945 = "TRIE")
  - Node count: uint32

For each node (indexed 0 to N-1):
  - Number of children: uint32
  - Is terminal: uint8
  - For each child:
    - Token ID: uint32
    - Child node index: uint32
```

Use `trie_decoding/convert_trie_to_binary.py` to convert pickle tries to this format.

## Building from Source

### Prerequisites

- NVIDIA GPU with compute capability 8.0+ (A100, H100, etc.)
- Docker with NVIDIA container runtime
- ~100GB disk space for build

### Build Steps

```bash
# Clone this fork
git clone <this-repo> tensorrt-llm-trie
cd tensorrt-llm-trie

# Start the development container
make -C docker devel_build
make -C docker devel_run

# Inside the container, build the wheel
cd /code/tensorrt_llm
python3 ./scripts/build_wheel.py --cuda_architectures "80-real"  # For A100
# Use "89-real" for H100, "90-real" for Hopper

# The wheel will be at: build/tensorrt_llm-*.whl
```

### Build Custom Triton Image

```bash
# Copy wheel to docker directory
cp build/tensorrt_llm-*.whl trie_decoding/docker/

# Build custom Triton image
cd trie_decoding/docker
docker build -t tritonserver-trtllm-trie:latest .
```

## Usage

### 1. Create a Trie

```python
from trie import Trie

trie = Trie()
# Add your product/item IDs
for item_id in item_ids:
    tokens = tokenizer.encode(item_id)
    trie.insert(tokens)

# Save as pickle (for Python fallback) and binary (for C++)
trie.save("trie.pkl")
```

### 2. Convert to Binary Format

```bash
python trie_decoding/convert_trie_to_binary.py trie.pkl trie.bin --verify
```

### 3. Configure Triton

In your model's `config.pbtxt`:

```protobuf
parameters: {
  key: "guided_decoding_backend"
  value: { string_value: "trie" }
}
parameters: {
  key: "trie_binary_path"
  value: { string_value: "/path/to/trie.bin" }
}
```

### 4. Run Inference

```python
import requests

response = requests.post(
    "http://localhost:8000/v2/models/ensemble/generate",
    json={
        "text_input": "recommend products for",
        "max_tokens": 10,
        "beam_width": 256,
        "temperature": 0.0
    }
)
```

## Performance

Tested on NVIDIA A100 40GB with Qwen3 0.6B model:

| Configuration | Throughput (RPS) | p50 Latency | p95 Latency |
|---------------|------------------|-------------|-------------|
| No masking | ~200 | 45ms | 80ms |
| Python trie mask (callback) | ~50 | 180ms | 250ms |
| **Native C++ trie (this fork)** | ~180 | 50ms | 90ms |

The native C++ implementation achieves **~3.6x higher throughput** compared to Python callbacks while maintaining low latency.

## Load Testing

```bash
# Run load test
python trie_decoding/loadtest.py \
    --host localhost \
    --port 8000 \
    --concurrency 30 \
    --requests 200 \
    --beam-width 256 \
    --output-len 4
```

## Troubleshooting

### "Invalid trie file format" error

Ensure your binary trie starts with magic number `0x54524945`. Use `convert_trie_to_binary.py --verify` to validate.

### Segmentation fault during loading

Check that:
1. All child indices are valid (< total node count)
2. The file isn't truncated
3. Node count matches actual data

### High latency despite native implementation

Verify the C++ backend is active by checking logs for:
```
[TensorRT-LLM][INFO] GuidedDecoder initialized with TRIE backend
```

If you see "Using Python trie mask processors", the fallback is active.

## License

This fork maintains the same Apache 2.0 license as TensorRT-LLM.

## References

- [xGR: Efficient Generative Recommendation Serving at Scale](https://arxiv.org/pdf/2512.11529)
- [TensorRT-LLM Documentation](https://nvidia.github.io/TensorRT-LLM/)
