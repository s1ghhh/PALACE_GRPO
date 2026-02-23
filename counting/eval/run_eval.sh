#!/bin/bash
# =============================================================================
# PALACE Evaluation Script Template
# Evaluates a trained checkpoint on a test parquet dataset
# =============================================================================

# ---- GPU ----
export CUDA_VISIBLE_DEVICES="0"

# ---- Model checkpoint ----
# Path to the HuggingFace-format actor checkpoint saved by the trainer
MODEL_PATH="./checkpoints/palace_grpo_Qwen2.5-3B-Instruct/global_step_256/actor/huggingface"

# ---- Test data ----
# Glob pattern for one or more test parquet files
GROUND_TRUTH_GLOB="counting/mk_data/v2_test_counting_dataset_OpenR1-Math-220k_1000.parquet"

# ---- Output ----
OUTPUT_FILE="./vllm_evaluation_results.jsonl"

# ---- Model-specific split string ----
# Qwen2.5 / Qwen3: "<|im_start|>assistant"
# LLaMA3 / DeepSeek: "<｜Assistant｜>"
SPLIT_STR="<|im_start|>assistant"

# ---- vLLM settings ----
TENSOR_PARALLEL_SIZE=1
GPU_MEMORY_UTILIZATION=0.85

python eval.py \
    --model_path "${MODEL_PATH}" \
    --ground_truth_glob "${GROUND_TRUTH_GLOB}" \
    --output_file "${OUTPUT_FILE}" \
    --split_str "${SPLIT_STR}" \
    --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}" \
    --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}" \
    --trust_remote_code \
    --vllm_sampling_params_json '{"temperature": 0.8, "max_tokens": 2048}'

# =============================================================================
# To evaluate a pre-generated JSONL (skip vLLM generation):
#
# python eval.py \
#     --predictions_file "${OUTPUT_FILE}" \
#     --ground_truth_glob "${GROUND_TRUTH_GLOB}" \
#     --output_file ./rescored_results.jsonl \
#     --split_str "${SPLIT_STR}"
# =============================================================================
