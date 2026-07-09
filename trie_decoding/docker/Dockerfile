# Custom Triton image with TRT-LLM built with native trie constraint integration
#
# Build instructions:
#   1. Build the TRT-LLM wheel from the repo root:
#      python3 ./scripts/build_wheel.py --cuda_architectures "80-real"
#   2. Copy the wheel to this directory:
#      cp build/tensorrt_llm-*.whl trie_decoding/docker/
#   3. Build the image:
#      docker build -t tritonserver-trtllm-trie:latest trie_decoding/docker/

FROM nvcr.io/nvidia/tritonserver:25.12-trtllm-python-py3

# Copy the custom TRT-LLM wheel (use wildcard to be version-agnostic)
COPY tensorrt_llm-*.whl /tmp/

# Uninstall the existing tensorrt_llm and install the custom one
RUN pip uninstall -y tensorrt_llm 2>/dev/null || true && \
    pip install /tmp/tensorrt_llm-*.whl && \
    rm /tmp/tensorrt_llm-*.whl

# Note: Import verification requires GPU, skip during build
# Verification can be done at runtime with:
#   python3 -c "import tensorrt_llm; print(tensorrt_llm.__version__)"
