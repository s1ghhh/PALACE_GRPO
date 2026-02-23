# eval.py

import json
import os
import re
import random
import math
import argparse
import glob
from typing import Any, Dict, Optional, Union, List

import pandas as pd
from tqdm import tqdm

# --- Helper functions (Remain the same) ---
IGNORE_INDEX = -100

def validate_response_structure(processed_str: str, do_print: bool) -> bool:
    if do_print:
        print("\n[Structure Validation]")
    validation_passed = True
    tags = {
        "think_start": ("<think>", 1),
        "think_end": ("</think>", 1),
    }
    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        if do_print:
            print(f"  {tag_str}: count={count}, position={pos}")
        if count != expected_count:
            if do_print:
                print(
                    f"  [Error] {tag_str} appears {count} times (expected {expected_count})"
                )
            validation_passed = False
    if "think_start" in positions and "think_end" in positions: # Check keys exist before access
        if positions["think_start"] > positions["think_end"]:
            if do_print:
                print(
                    "  [Error] Incorrect tag order: Expected <think>...</think>"
                )
            validation_passed = False
        else:
            if do_print:
                print("  Tag sequence validation passed")
            
    return validation_passed

def _extract_sql(message): # Unused in score calculation path, remains as is
    pattern = r"```sql(.*?)```$"
    matches = re.findall(pattern, message, flags=re.DOTALL | re.MULTILINE)
    if matches:
        return matches[-1].strip()
    else:
        return None

def _extract_number_from_json(text: str) -> Optional[int]:
    if text is None:
        return None
    try:
        match = re.search(r'\{.*?\}', text, re.DOTALL)
        json_str_to_parse = None
        if match:
            json_str_to_parse = match.group(0)
        elif text.strip().startswith("{") and text.strip().endswith("}"): 
            json_str_to_parse = text.strip()

        if json_str_to_parse:
            data = json.loads(json_str_to_parse)
            count = data.get("count")
            if isinstance(count, int):
                return count
            elif isinstance(count, str):
                numbers = re.findall(r'-?\d+', count)
                return int(numbers[-1]) if numbers else None
        
        return None 

    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    except Exception:
        return None


def extract_solution(solution_str: str, split_str: str="<|im_start|>assistant"):
    if split_str in solution_str:
        processed_str = solution_str.split(split_str, 1)[1]
    else:
        raise ValueError(f"Split string '{split_str}' not found in solution: '{solution_str[:200]}...'")

    try:
        if "</think>" not in processed_str:
             return None, processed_str 

        final_answer_part = processed_str.split("</think>", 1)[1] 

        if not final_answer_part: 
            return None, processed_str
            
    except IndexError:
        return None, processed_str
    
    pred_number = _extract_number_from_json(final_answer_part)
    return pred_number, processed_str

class CountingRewardTask:
    def __init__(self, ground_truth_target_value: Optional[int] = None, db_path: Optional[str] = None):
        self.default_ground_truth_target_value = ground_truth_target_value

    def _compute_raw_reward(self, pred: Optional[int], target: int, reward_type="relative", threshold=0, sigma=1.0) -> float:
        if pred is None:
            return 0.0
        error = abs(pred - target)
        if reward_type == "relative":
            if target == 0:
                return 1.0 if pred == 0 else 0.0
            if abs(target) < 1e-9: 
                return 1.0 if error < 1e-9 else 0.0 
            else:
                return max(0.0, min(1.0, 1.0 - (error / abs(target))))
        elif reward_type == "neg_abs":
            return float(-error)
        elif reward_type == "neg_mse":
            return float(-(error ** 2))
        elif reward_type == "gaussian":
            if sigma == 0:
                 return 1.0 if error == 0 else 0.0
            return math.exp(-((pred - target) ** 2) / (2 * (sigma ** 2)))
        elif reward_type == "threshold":
            return 1.0 if error <= threshold else 0.0
        else:
            raise ValueError(f"Unknown reward_type: {reward_type}")

    def compute_score(self, solution_str: str,
                    ground_truth_context_or_question: Optional[str] = None, 
                    split_str: str ="<|im_start|>assistant",
                    ground_truth_target_value: Optional[int] = None,
                    reward_type: str = "relative",
                    threshold: int = 0,
                    sigma: float = 1.0,
        ):
        target_val = ground_truth_target_value if ground_truth_target_value is not None else self.default_ground_truth_target_value
        if target_val is None:
            raise ValueError("Target value for counting is not defined for this item.")

        pred_number, processed_assistant_message = extract_solution(
            solution_str=solution_str,
            split_str=split_str
        )
        
        do_print = False 
        is_format_correct = validate_response_structure(
            processed_assistant_message, do_print=do_print
        )

        final_score_val = 0.0 
        extracted_num_for_diag = pred_number 

        if not is_format_correct:
            final_score_val = 0.0
        else:
            if pred_number is None:
                final_score_val = 0.0 
            else:
                raw_reward = self._compute_raw_reward(
                    pred=pred_number,
                    target=target_val,
                    reward_type=reward_type,
                    threshold=threshold,
                    sigma=sigma
                )
                final_score_val = raw_reward
        
        return final_score_val, final_score_val, final_score_val, extracted_num_for_diag, is_format_correct


def load_ground_truth(glob_pattern: str) -> Dict[str, Dict[str, Any]]:
    gt_files = glob.glob(glob_pattern)
    if not gt_files:
        raise FileNotFoundError(f"No ground truth files found matching pattern: {glob_pattern}")
    
    print(f"Found ground truth files: {gt_files}")
    all_gt_data = []
    for f_path in gt_files:
        try:
            df = pd.read_parquet(f_path)
            all_gt_data.append(df)
        except Exception as e:
            print(f"Error reading or processing parquet file {f_path}: {e}")
            continue
    
    if not all_gt_data:
        raise ValueError("No data loaded from ground truth files. They might be empty or unreadable.")

    gt_df = pd.concat(all_gt_data, ignore_index=True)
    
    if 'ids' not in gt_df.columns or 'ground_truth' not in gt_df.columns:
        raise ValueError("Ground truth DataFrame must contain 'ids' and 'ground_truth' columns.")

    ground_truths_map = {}
    for _, row in gt_df.iterrows():
        ground_truths_map[row['ids']] = {
            'ground_truth': int(row['ground_truth']),
            'prompt': row.get('prompt', '') 
        }
    return ground_truths_map


def load_predictions_from_file(predictions_file: str) -> list[Dict[str, Any]]:
    predictions = []
    with open(predictions_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                predictions.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Skipping invalid JSON line in {predictions_file}: {line.strip()} - Error: {e}")
    for pred in predictions:
        if 'ids' not in pred or 'generated_text' not in pred:
            raise ValueError("Each prediction item from file must have 'ids' and 'generated_text' keys.")
    return predictions

# --- vLLM Generation Function (Remains the same) ---
def generate_with_vllm(
    model_path: str,
    prompts_dict: Dict[str, str], 
    split_str_for_model_prompt: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    vllm_sampling_params_json: Optional[str] = None,
    trust_remote_code: bool = False,
) -> List[Dict[str, Any]]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        raise ImportError("vLLM is not installed. Please install it with `pip install vllm` to use generation mode.")

    print(f"Initializing vLLM with model: {model_path}")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=trust_remote_code,
    )

    default_sampling_params = {"temperature": 0.80, "max_tokens": 4096}
    if vllm_sampling_params_json:
        try:
            user_sampling_params = json.loads(vllm_sampling_params_json)
            default_sampling_params.update(user_sampling_params)
        except json.JSONDecodeError as e:
            print(f"Warning: Could not parse vllm_sampling_params_json: {e}. Using defaults.")
    
    sampling_params = SamplingParams(**default_sampling_params)
    print(f"Using vLLM sampling params: {sampling_params}")

    vllm_prompts = []
    ids_order = []
    for item_id, user_question in prompts_dict.items():
        # full_model_input_prompt = f"User: {user_question}<|im_end|>\n{split_str_for_model_prompt}\n" 
        # print(user_question)
        # print(split_str_for_model_prompt)
        vllm_prompts.append(user_question)
        ids_order.append(item_id)

    if not vllm_prompts:
        print("No prompts to generate. Exiting vLLM generation.")
        return []

    print(f"Generating responses for {len(vllm_prompts)} prompts using vLLM...")
    vllm_outputs = llm.generate(vllm_prompts, sampling_params)
    print("vLLM generation complete.")

    generated_predictions = []
    for i, output in enumerate(tqdm(vllm_outputs, desc="Processing vLLM outputs")):
        item_id = ids_order[i]
        input_prompt_given_to_vllm = output.prompt
        model_generated_suffix = output.outputs[0].text.strip()
        full_generated_text = input_prompt_given_to_vllm + model_generated_suffix
        
        generated_predictions.append({
            "ids": item_id,
            "generated_text": full_generated_text
        })
    return generated_predictions


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions for Counting Task.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions_file", type=str, default=None,
                        help="Path to the JSONL file containing model predictions.")
    group.add_argument("--model_path", type=str, default=None,
                        help="Path to the vLLM model for on-the-fly generation.")

    parser.add_argument("--ground_truth_glob", type=str, required=True,
                        help="Glob pattern for ground truth parquet files.")
    parser.add_argument("--output_file", type=str, default="evaluation_results.jsonl",
                        help="Path to save detailed evaluation results (JSONL format).")
    parser.add_argument("--split_str", type=str, default="<|im_start|>assistant",
                        help="String to split model output / construct vLLM prompt.")
    
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size for vLLM.")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="GPU memory utilization for vLLM.")
    parser.add_argument("--vllm_sampling_params_json", type=str, default=None,
                        help="JSON string for vLLM SamplingParams.")
    parser.add_argument("--trust_remote_code", action="store_true", help="Trust remote code for vLLM.")
    
    args = parser.parse_args()

    print("Loading ground truth data...")
    ground_truth_map = load_ground_truth(args.ground_truth_glob)
    print(f"Loaded {len(ground_truth_map)} ground truth items.")

    predictions_data: List[Dict[str, Any]] = []
    if args.predictions_file:
        print(f"Loading predictions from file: {args.predictions_file}")
        predictions_data = load_predictions_from_file(args.predictions_file)
    elif args.model_path:
        print(f"Generating predictions using vLLM model: {args.model_path}")
        prompts_for_vllm = {}
        for item_id, data in ground_truth_map.items():
            prompt = data.get('prompt')
            if not prompt:
                print(f"Warning: ID '{item_id}' in ground truth is missing 'prompt' field. Skipping for generation.")
                continue
            prompts_for_vllm[item_id] = prompt
        
        if not prompts_for_vllm:
            if ground_truth_map and not any('prompt' in data for data in ground_truth_map.values()):
                 raise ValueError("Ground truth DataFrame must contain 'prompt' column for vLLM generation mode.")
            else:
                print("No valid prompts found in ground truth data for vLLM generation after filtering. Exiting.")
                return 

        predictions_data = generate_with_vllm(
            model_path=args.model_path,
            prompts_dict=prompts_for_vllm,
            split_str_for_model_prompt=args.split_str,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            vllm_sampling_params_json=args.vllm_sampling_params_json,
            trust_remote_code=args.trust_remote_code
        )
        if not predictions_data:
             print("No predictions were generated by vLLM. Exiting.")
             return
    else:
        raise ValueError("Either --predictions_file or --model_path must be specified.")

    print(f"Loaded/Generated {len(predictions_data)} predictions.")

    counting_task_evaluator = CountingRewardTask()

    evaluation_items_to_process = [] 
    predictions_map = {pred['ids']: pred['generated_text'] for pred in predictions_data}

    for item_id, gt_info in ground_truth_map.items():
        if item_id not in predictions_map:
            print(f"Warning: ID '{item_id}' from ground truth not found in predictions. Skipping.")
            continue
        
        model_output_str = predictions_map[item_id]
        gt_value = gt_info['ground_truth']

        evaluation_items_to_process.append({ 
            "ids": item_id,
            "model_output": model_output_str,
            "ground_truth_val": gt_value,
            "prompt": gt_info.get('prompt', '')
        })

    if not evaluation_items_to_process:
        print("No items to evaluate after matching predictions with ground truth. Exiting.")
        return

    print(f"Prepared {len(evaluation_items_to_process)} items for evaluation.")

    results = []
    all_scores = []
    format_errors = 0 
    extraction_errors = 0 
    
    # NEW: Initialize accumulators for new metrics
    total_absolute_error = 0.0
    count_for_mne_and_acc33 = 0 # N for MNE and Acc33 (successful extractions)
    total_relative_error_sum = 0.0
    count_for_mre = 0           # N for MRE (successful extractions AND gt != 0)
    count_within_33_margin = 0
    total_samples = len(evaluation_items_to_process)

    pbar = tqdm(total=len(evaluation_items_to_process), desc="Processing evaluations")
    for item_info in evaluation_items_to_process:
        try:
            score_val, _, _, extracted_num, is_fmt_ok = counting_task_evaluator.compute_score(
                solution_str=item_info["model_output"],
                ground_truth_target_value=item_info["ground_truth_val"], 
                reward_type="relative", 
                split_str=args.split_str
            )

            all_scores.append(score_val)
            gt_val = item_info["ground_truth_val"] # Ground truth value
            
            if not is_fmt_ok: 
                format_errors += 1
            elif extracted_num is None : 
                extraction_errors +=1
                if score_val != 0.0: 
                    print(f"Warning: Score is {score_val} for item {item_info['ids']} but extracted_num is None and format is OK. Check logic.")
            else: # Format is OK AND number was extracted
                # NEW: Calculate for new metrics if number extracted
                count_for_mne_and_acc33 += 1
                abs_error = abs(extracted_num - gt_val)
                total_absolute_error += abs_error

                # For Acc33
                if gt_val == 0:
                    if extracted_num == 0: # Relative error is 0, so <= 0.33
                        count_within_33_margin += 1
                else: # gt_val != 0
                    relative_error = abs_error / abs(gt_val)
                    if relative_error <= 0.33:
                        count_within_33_margin += 1
                    
                    # For MRE (only if gt_val != 0)
                    total_relative_error_sum += relative_error
                    count_for_mre += 1


            results.append({
                "ids": item_info["ids"],
                "score_relative": score_val,
                "predicted_number": extracted_num,
                "ground_truth_number": gt_val,
                "is_format_correct": is_fmt_ok,
                "model_output_preview": item_info["model_output"] 
            })
        except Exception as e: 
            print(f"Error processing task for ID {item_info['ids']}: {e}")
            all_scores.append(0.0) 
            results.append({
                "ids": item_info["ids"],
                "score_relative": 0.0,
                "predicted_number": None,
                "ground_truth_number": item_info["ground_truth_val"],
                "is_format_correct": False, 
                "model_output_preview": item_info["model_output"], 
                "error": str(e)
            })
            format_errors +=1 
        pbar.update(1)
    pbar.close()

    if all_scores:
        average_score = sum(all_scores) / total_samples 
        print(f"\n--- Evaluation Summary ---")
        print(f"Total items processed (including errors): {total_samples}")
        print(f"Total items contributing to score: {len(all_scores)}")
        print(f"Average Relative Score (0-1 range, higher is better): {average_score:.4f}")
        print(f"Items with format/processing errors (score 0): {format_errors}")
        print(f"Items with correct format but number not extractable (score 0): {extraction_errors}")
        
        # NEW: Calculate and print new metrics
        if total_samples > 0:
            mean_numeric_error = total_absolute_error / total_samples
            accuracy_33_margin = count_within_33_margin / total_samples 
            print(f"Mean Numeric Error (avg |pred-gt|, lower is better, for {total_samples} samples): {mean_numeric_error:.4f}")
            print(f"Accuracy within 33% Margin (higher is better, for {total_samples} samples): {accuracy_33_margin:.4f}")
        else:
            print("Mean Numeric Error: Not calculable (no samples).")
            print("Accuracy within 33% Margin: Not calculable (no samples).")

        if total_samples > 0:
            mean_relative_error = total_relative_error_sum / total_samples
            print(f"Mean Relative Error (avg |pred-gt|/|gt|, lower is better, for {total_samples} samples): {mean_relative_error:.4f}")
        else:
            print("Mean Relative Error: Not calculable (no samples).")

    else:
        print("No items were successfully evaluated.")

    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f_out:
            for res_item in results:
                f_out.write(json.dumps(res_item) + '\n')
        print(f"Detailed evaluation results saved to: {args.output_file}")

    print("Evaluation complete.")

if __name__ == "__main__":
    main()