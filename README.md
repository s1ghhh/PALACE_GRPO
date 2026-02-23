# PALACE_GRPO — Training Code

This repository contains the GRPO training code used in the [PALACE](https://arxiv.org/pdf/2508.00912) paper. It extends [verl](https://github.com/volcengine/verl) (Volcano Engine RL for LLMs) with the PALACE task module.

**Resources:**
- 🤗 Models: [s1ghhh/palace-predictive-auditing](https://huggingface.co/collections/s1ghhh/palace-predictive-auditing)
- 🤗 Datasets: [s1ghhh/PALACE_GRPO](https://huggingface.co/datasets/s1ghhh/PALACE_GRPO)

---

## Models

| Model | HuggingFace |
|-------|-------------|
| Qwen2.5-1.5B — Math | [s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Math](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Math) |
| Qwen2.5-1.5B — Code | [s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Code](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Code) |
| Qwen2.5-1.5B — Medical | [s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Medical](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Medical) |
| Qwen2.5-1.5B — General | [s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-General](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-General) |
| Qwen2.5-1.5B — Merged 4-Domain | [s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Merged4Domain](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-1.5B-Merged4Domain) |
| Qwen2.5-3B — Merged 4-Domain | [s1ghhh/PALACE_GRPO_Qwen2.5-3B-Merged4Domain](https://huggingface.co/s1ghhh/PALACE_GRPO_Qwen2.5-3B-Merged4Domain) |
| LLaMA-3 3B — Merged 4-Domain | [s1ghhh/PALACE_GRPO_Llama3-3B-Merged4Domain](https://huggingface.co/s1ghhh/PALACE_GRPO_Llama3-3B-Merged4Domain) |

---

## Datasets

All training and test sets are hosted at [s1ghhh/PALACE_GRPO](https://huggingface.co/datasets/s1ghhh/PALACE_GRPO).

**Qwen format** (`Qwen_v2_*`):

| Split | Domain | File |
|-------|--------|------|
| Train | Math (OpenR1-220k) | `Qwen_v2_train_counting_dataset_OpenR1-Math-220k_90258.parquet` |
| Train | Math (OpenThoughts) | `Qwen_v2_train_counting_dataset_OpenThoughts-114k-math_88120.parquet` |
| Train | Code | `Qwen_v2_train_counting_dataset_OpenThoughts-114k-Code_decontaminated_15372.parquet` |
| Train | Medical | `Qwen_v2_train_counting_dataset_Medical-R1-Distill-Data_21000.parquet` |
| Train | General | `Qwen_v2_train_counting_dataset_reasoning-v1-20m_100982.parquet` |
| Train | Merged 4-Domain | `Qwen_v2_train_merged_sampled_4datasets_15k_each.parquet` |
| Test (1k each) | All domains | `Qwen_v2_test_counting_dataset_*.parquet` |

**LLaMA-3 format** (`llama3_v2_*`): same domains, same splits, same naming pattern with `llama3_` prefix.

---

## Repository Structure

```
PALACE_verl/
├── counting/                   # PALACE task module
│   ├── verl/
│   │   ├── reward_manager/
│   │   │   └── Counting.py     # GRPO reward manager
│   │   └── utils/reward_score/
│   │       ├── counting_utils.py        # Reward scoring (Qwen)
│   │       └── counting_utils_llama.py  # Reward scoring (LLaMA)
│   ├── mk_data/                # Dataset construction scripts
│   ├── training_scripts/
│   │   └── run_training.sh     # Training launch template
│   └── eval/
│       ├── eval.py             # Evaluation script
│       └── run_eval.sh         # Evaluation launch template
├── verl/                       # Core verl library
├── examples/                   # verl usage examples
└── tests/
```

---

## Installation

```bash
git clone <repo-url>
cd PALACE_verl
pip install -e .
pip install vllm==0.6.3
```

Requires Python ≥ 3.10, PyTorch ≥ 2.0, CUDA ≥ 11.8.

---

## Training

Download the datasets from [s1ghhh/PALACE_GRPO](https://huggingface.co/datasets/s1ghhh/PALACE_GRPO), then edit `counting/training_scripts/run_training.sh` to set your model and data paths:

```bash
bash counting/training_scripts/run_training.sh
```

Key hyperparameters in the script:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `MODEL_PATH` | Base model (HuggingFace name or local path) | `Qwen/Qwen2.5-3B-Instruct` |
| `data.train_batch_size` | Total batch size | `128` |
| `data.max_prompt_length` | Max prompt length (tokens) | `4096` |
| `data.max_response_length` | Max response length (tokens) | `2048` |
| `actor_rollout_ref.rollout.n` | GRPO rollouts per prompt | `8` |
| `trainer.total_epochs` | Training epochs | `5` |

Checkpoints are saved as:
```
<output_dir>/global_step_N/actor/huggingface/
```

To build datasets from scratch instead of downloading, see `counting/mk_data/get_parquet.py`.

---

## Evaluation

```bash
cd counting/eval
# edit run_eval.sh to set MODEL_PATH and GROUND_TRUTH_GLOB
bash run_eval.sh
```

To score pre-generated predictions without running vLLM:

```bash
python eval.py \
    --predictions_file ./my_outputs.jsonl \
    --ground_truth_glob "path/to/test.parquet" \
    --output_file ./scored_results.jsonl \
    --split_str "<|im_start|>assistant"
```

**Metrics reported:**

| Metric | Description |
|--------|-------------|
| Average Relative Score (↑) | `mean(max(0, 1 − |pred−gt| / |gt|))` |
| Mean Numeric Error (↓) | `mean(|pred − gt|)` |
| Accuracy within 33% Margin (↑) | Fraction with relative error ≤ 0.33 |
| Mean Relative Error (↓) | `mean(|pred − gt| / |gt|)` |

**`split_str` by model family:**

| Model family | `--split_str` |
|---|---|
| Qwen2.5 / Qwen3 | `<\|im_start\|>assistant` |
| LLaMA-3 | `<｜Assistant｜>` |

---

## Reference


```bibtex
@article{wang2025predictive,
  title={Predictive Auditing of Hidden Tokens in LLM APIs via Reasoning Length Estimation},
  author={Wang, Ziyao and Sun, Guoheng and He, Yexiao and Shen, Zheyu and Tian, Bowei and Li, Ang},
  journal={arXiv preprint arXiv:2508.00912},
  year={2025}
}
```
