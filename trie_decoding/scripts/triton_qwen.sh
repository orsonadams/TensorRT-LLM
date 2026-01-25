#!/bin/bash
###############################################################################
# Qwen3-0.6B: Convert, Build, and Run with TensorRT-LLM + Triton
# 
# This script builds TensorRT engines and sets up Triton for Qwen3 models
# with optional native C++ trie-based constrained decoding.
###############################################################################
set -e

# Get script directory and repo root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE=${WORKSPACE:-/workspace}

cd ${WORKSPACE}

###############################################################################
# Configuration
###############################################################################
MODEL_NAME=qwen3-0.6b
HF_MODEL=Qwen/Qwen3-0.6B
HF_MODEL_DIR=models/${MODEL_NAME}
CKPT_DIR=output/ckpt/${MODEL_NAME}
ENGINE_DIR=output/engines/${MODEL_NAME}
TRITON_REPO=output/triton_repo/${MODEL_NAME}

# Build settings
DTYPE=float16
TP_SIZE=1
MAX_BATCH_SIZE=8
MAX_INPUT_LEN=512
MAX_SEQ_LEN=528
MAX_BEAM_WIDTH=128

# Trie-based constrained decoding
TRIE_PATH=${TRIE_PATH:-}
TRIE_BINARY_PATH=${TRIE_BINARY_PATH:-}
GUIDED_DECODING_BACKEND=""  # "", "trie" for native C++
KV_CACHE_FRACTION=0.5

###############################################################################
# Parse arguments
###############################################################################
BUILD_ONLY=false
START_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --build-only) BUILD_ONLY=true; shift ;;
        --start-only) START_ONLY=true; shift ;;
        --beam-width) MAX_BEAM_WIDTH=$2; shift 2 ;;
        --input-len)  MAX_INPUT_LEN=$2; MAX_SEQ_LEN=$((MAX_INPUT_LEN + 16)); shift 2 ;;
        --batch-size) MAX_BATCH_SIZE=$2; shift 2 ;;
        --kv-cache-fraction) KV_CACHE_FRACTION=$2; shift 2 ;;
        --model)      MODEL_NAME=$2; shift 2 ;;
        --hf-model)   HF_MODEL=$2; shift 2 ;;
        --trie-path)  TRIE_PATH=$2; shift 2 ;;
        --trie-binary-path) TRIE_BINARY_PATH=$2; GUIDED_DECODING_BACKEND="trie"; shift 2 ;;
        --native-trie) GUIDED_DECODING_BACKEND="trie"; shift ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --build-only           Build engines only, don't start server"
            echo "  --start-only           Skip build, just start Triton server"
            echo "  --beam-width N         Set beam width (default: 128)"
            echo "  --input-len N          Max input length (default: 512)"
            echo "  --batch-size N         Max batch size (default: 8)"
            echo "  --kv-cache-fraction F  GPU memory for KV cache (default: 0.5)"
            echo "  --model NAME           Model name (default: qwen3-0.6b)"
            echo "  --hf-model HF_NAME     HuggingFace model (default: Qwen/Qwen3-0.6B)"
            echo "  --trie-path PATH       Path to pickle trie file (Python fallback)"
            echo "  --trie-binary-path P   Path to binary trie file (enables native C++)"
            echo "  --native-trie          Enable native C++ trie decoding"
            echo "  -h, --help             Show this help message"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Update paths based on model name
HF_MODEL_DIR=models/${MODEL_NAME}
CKPT_DIR=output/ckpt/${MODEL_NAME}
ENGINE_DIR=output/engines/${MODEL_NAME}
TRITON_REPO=output/triton_repo/${MODEL_NAME}

###############################################################################
# Step 1: Download model (if needed)
###############################################################################
download_model() {
    echo "=== Step 1: Downloading model ==="
    if [ -d "${HF_MODEL_DIR}" ] && [ -f "${HF_MODEL_DIR}/config.json" ]; then
        echo "Model already exists at ${HF_MODEL_DIR}"
    else
        echo "Downloading ${HF_MODEL}..."
        mkdir -p ${HF_MODEL_DIR}
        huggingface-cli download ${HF_MODEL} --local-dir ${HF_MODEL_DIR}
    fi
}

###############################################################################
# Step 2: Convert checkpoint
###############################################################################
convert_checkpoint() {
    echo "=== Step 2: Converting checkpoint ==="
    rm -rf ${CKPT_DIR}
    mkdir -p ${CKPT_DIR}
    
    python3 ${REPO_ROOT}/examples/models/core/qwen/convert_checkpoint.py \
        --model_dir ${HF_MODEL_DIR} \
        --output_dir ${CKPT_DIR} \
        --dtype ${DTYPE} \
        --tp_size ${TP_SIZE}
    
    echo "Checkpoint saved to ${CKPT_DIR}"
}

###############################################################################
# Step 3: Build TensorRT engine
###############################################################################
build_engine() {
    echo "=== Step 3: Building TensorRT engine ==="
    rm -rf ${ENGINE_DIR}
    mkdir -p ${ENGINE_DIR}
    
    TIMING_CACHE=output/timing_cache/${MODEL_NAME}.cache
    mkdir -p output/timing_cache
    
    CACHE_ARGS=""
    if [ -f "${TIMING_CACHE}" ]; then
        echo "Using timing cache: ${TIMING_CACHE}"
        CACHE_ARGS="--input_timing_cache ${TIMING_CACHE}"
    fi
    
    trtllm-build \
        --checkpoint_dir ${CKPT_DIR} \
        --output_dir ${ENGINE_DIR} \
        --gemm_plugin ${DTYPE} \
        --max_batch_size ${MAX_BATCH_SIZE} \
        --max_input_len ${MAX_INPUT_LEN} \
        --max_seq_len ${MAX_SEQ_LEN} \
        --max_beam_width ${MAX_BEAM_WIDTH} \
        ${CACHE_ARGS} \
        --output_timing_cache ${TIMING_CACHE}
    
    echo "Engine saved to ${ENGINE_DIR}"
}

###############################################################################
# Step 4: Setup Triton repository
###############################################################################
setup_triton_repo() {
    echo "=== Step 4: Setting up Triton repository ==="
    rm -rf ${TRITON_REPO}
    cp -r ${REPO_ROOT}/triton_backend/all_models/inflight_batcher_llm ${TRITON_REPO}
    
    # tensorrt_llm config
    python3 ${REPO_ROOT}/triton_backend/tools/fill_template.py \
        -i ${TRITON_REPO}/tensorrt_llm/config.pbtxt \
        "triton_backend:python,triton_max_batch_size:${MAX_BATCH_SIZE},decoupled_mode:False,max_beam_width:${MAX_BEAM_WIDTH},engine_dir:${WORKSPACE}/${ENGINE_DIR},kv_cache_free_gpu_mem_fraction:${KV_CACHE_FRACTION},exclude_input_in_output:True,enable_kv_cache_reuse:False,batching_strategy:inflight_fused_batching,max_queue_delay_microseconds:200,enable_chunked_context:False,max_queue_size:0,batch_scheduler_policy:guaranteed_no_evict,encoder_input_features_data_type:TYPE_FP16,logits_datatype:TYPE_FP16,prompt_embedding_table_data_type:TYPE_FP16,encoder_engine_dir:,max_tokens_in_paged_kv_cache:,max_attention_window_size:,sink_token_length:,cross_kv_cache_fraction:,kv_cache_host_memory_bytes:0,kv_cache_onboard_blocks:True,enable_trt_overlap:False,cancellation_check_period_ms:100,stats_check_period_ms:100,iter_stats_max_iterations:1000,request_stats_max_iterations:0,normalize_log_probs:True,gpu_device_ids:,participant_ids:,num_nodes:,lora_cache_optimal_adapter_size:,lora_cache_max_adapter_size:,lora_cache_gpu_memory_fraction:,lora_cache_host_memory_bytes:,lora_prefetch_dir:,decoding_mode:,lookahead_window_size:,lookahead_ngram_size:,lookahead_verification_set_size:,medusa_choices:,eagle_choices:,gpu_weights_percent:,enable_context_fmha_fp32_acc:,multi_block_mode:,cuda_graph_mode:,cuda_graph_cache_size:,speculative_decoding_fast_logits:,tokenizer_dir:,guided_decoding_backend:${GUIDED_DECODING_BACKEND},xgrammar_tokenizer_info_path:,enable_trie_mask:false,trie_path:${TRIE_PATH},trie_binary_path:${TRIE_BINARY_PATH}"
    
    # preprocessing config
    python3 ${REPO_ROOT}/triton_backend/tools/fill_template.py \
        -i ${TRITON_REPO}/preprocessing/config.pbtxt \
        "tokenizer_dir:${WORKSPACE}/${HF_MODEL_DIR},triton_max_batch_size:${MAX_BATCH_SIZE},preprocessing_instance_count:2,add_special_tokens:True,max_num_images:0,multimodal_model_path:,engine_dir:"
    
    # postprocessing config
    python3 ${REPO_ROOT}/triton_backend/tools/fill_template.py \
        -i ${TRITON_REPO}/postprocessing/config.pbtxt \
        "tokenizer_dir:${WORKSPACE}/${HF_MODEL_DIR},triton_max_batch_size:${MAX_BATCH_SIZE},postprocessing_instance_count:2,skip_special_tokens:True"
    
    # ensemble config
    python3 ${REPO_ROOT}/triton_backend/tools/fill_template.py \
        -i ${TRITON_REPO}/ensemble/config.pbtxt \
        "triton_max_batch_size:${MAX_BATCH_SIZE},logits_datatype:TYPE_FP16"
    
    # tensorrt_llm_bls config
    python3 ${REPO_ROOT}/triton_backend/tools/fill_template.py \
        -i ${TRITON_REPO}/tensorrt_llm_bls/config.pbtxt \
        "triton_max_batch_size:${MAX_BATCH_SIZE},decoupled_mode:False,bls_instance_count:1,accumulate_tokens:False,logits_datatype:TYPE_FP16,prompt_embedding_table_data_type:TYPE_FP16,tensorrt_llm_model_name:tensorrt_llm,tensorrt_llm_draft_model_name:,multimodal_encoders_name:"
    
    # Verify no unsubstituted variables
    echo "Checking for unsubstituted template variables..."
    if grep -rq '\${' ${TRITON_REPO}/*/config.pbtxt 2>/dev/null; then
        echo "WARNING: Some template variables may not be substituted"
    fi
    
    echo "✓ Triton repository ready"
}

###############################################################################
# Step 5: Start Triton server
###############################################################################
start_triton() {
    echo "=== Step 5: Starting Triton server ==="
    echo "Model: ${MODEL_NAME}"
    echo "Engine: ${ENGINE_DIR}"
    echo "Max batch size: ${MAX_BATCH_SIZE}"
    echo "Max beam width: ${MAX_BEAM_WIDTH}"
    if [ -n "${GUIDED_DECODING_BACKEND}" ]; then
        echo "Guided decoding: ${GUIDED_DECODING_BACKEND}"
        echo "Trie binary path: ${TRIE_BINARY_PATH}"
    fi
    echo ""
    
    tritonserver \
        --model-repository=${WORKSPACE}/${TRITON_REPO} \
        --http-port=8000 \
        --grpc-port=8001 \
        --metrics-port=8002 \
        --log-verbose=0
}

###############################################################################
# Main
###############################################################################
echo "========================================================================"
echo "Qwen TensorRT-LLM + Triton"
echo "========================================================================"
echo "Configuration:"
echo "  Model: ${MODEL_NAME}"
echo "  HF Model: ${HF_MODEL}"
echo "  DTYPE: ${DTYPE}"
echo "  MAX_INPUT_LEN: ${MAX_INPUT_LEN}"
echo "  MAX_SEQ_LEN: ${MAX_SEQ_LEN}"
echo "  MAX_BEAM_WIDTH: ${MAX_BEAM_WIDTH}"
echo "  MAX_BATCH_SIZE: ${MAX_BATCH_SIZE}"
if [ -n "${GUIDED_DECODING_BACKEND}" ]; then
    echo "  GUIDED_DECODING: ${GUIDED_DECODING_BACKEND}"
fi
echo "========================================================================"
echo ""

if [ "$START_ONLY" = true ]; then
    start_triton
elif [ "$BUILD_ONLY" = true ]; then
    download_model
    convert_checkpoint
    build_engine
    setup_triton_repo
    echo ""
    echo "Build complete! Run with: $0 --start-only"
else
    download_model
    convert_checkpoint
    build_engine
    setup_triton_repo
    start_triton
fi
