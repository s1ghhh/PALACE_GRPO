import json
import os
# from pathlib import Path # May be needed by data loaders, kept for now
from typing import Any
from typing import Dict
# from typing import List # May be needed by data loaders or if compute_reward returns list
from typing import Optional
from typing import Union
# import signal # Not used
from datasets import load_dataset, Dataset # May be needed by data loaders
# import multiprocessing # Not used by CountingRewardTask
# import gc # Not used by CountingRewardTask
import ray
import re
import random
import math # For CountingTask's gaussian reward

# --- Helper functions (validate_response_structure, extract_solution, etc.) are assumed to be the same as in the previous version ---
# --- For brevity, I'm only showing the changed CountingRewardTask class and its methods ---

# (Keep the existing helper functions: validate_response_structure, extract_solution)

# Make sure these helper functions are defined in your actual file:
# validate_response_structure, extract_solution



IGNORE_INDEX = -100
# def validate_response_structure(processed_str: str, do_print: bool) -> bool:
#     """Performs comprehensive validation of response structure.

#     Args:
#         processed_str: Processed response string from the model

#     Returns:
#         Boolean indicating whether all formatting requirements are met
#     """
#     if do_print:
#         print("\n[Structure Validation]")
#     validation_passed = True

#     # Check required tags
#     tags = {
#         "think_start": ("<think>", 1),
#         "think_end": ("</think>", 1),
#     }

#     positions = {}
#     for tag_name, (tag_str, expected_count) in tags.items():
#         count = processed_str.count(tag_str)
#         positions[tag_name] = pos = processed_str.find(tag_str)
#         if do_print:
#             print(f"  {tag_str}: count={count}, position={pos}")

#         if count != expected_count:
#             if do_print:
#                 print(
#                     f"  [Error] {tag_str} appears {count} times (expected {expected_count})"
#                 )
#             validation_passed = False

#     # Verify tag order
#     if (
#         positions["think_start"] > positions["think_end"]
#     ):
#         if do_print:
#             print(
#                 "  [Error] Incorrect tag order: Expected <think>...</think><answer>...</answer>"
#             )
#         validation_passed = False
#     else:
#         if do_print:
#             print("  Tag sequence validation passed")
#     # import pdb; pdb.set_trace()
#     return validation_passed


def validate_response_structure(processed_str: str, do_print: bool) -> bool:
    """Performs loose validation of response structure, checking only for the presence of think tags.

    Args:
        processed_str: Processed response string from the model
        do_print: Boolean indicating whether to print debug messages

    Returns:
        Boolean indicating whether both <think> and </think> tags are present.
    """
    if do_print:
        print("\n[Loose Structure Validation]")
    
    has_think_start = "<think>" in processed_str
    has_think_end = "</think>" in processed_str

    validation_passed = has_think_start and has_think_end

    if do_print:
        print(f"  <think> tag present: {has_think_start}")
        print(f"  </think> tag present: {has_think_end}")
        if not validation_passed:
            print("  [Error] One or both think tags are missing.")
        else:
            print("  Tag presence validation passed.")

    return validation_passed


def _extract_number_from_json(text: str) -> Optional[int]:
    """Extract the integer from a JSON string in the format {"count": int or str} or raw text."""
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
                numbers = re.findall(r'-?\d+', count) # support negative numbers
                return int(numbers[-1]) if numbers else None
            # If count is not int or str, or not present, it will fall through to raw number extraction
        
        return None

    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    except Exception: # Catch any other error during extraction
        return None

def extract_solution(solution_str: str, split_str: str="<|im_start|>assistant"):
    """Extracts the final answer from the model's response string.

    Args:
        solution_str: Raw response string from the language model

    Returns:
        Tuple containing (extracted_answer, processed_string)
    """
    # Split response to isolate assistant output
    # import pdb; pdb.set_trace()
    if split_str in solution_str:
        processed_str = solution_str.split(split_str, 1)[1]
    else:
        print("_____________")
        print(solution_str)
        print("_____________")
        raise ValueError("No assistant response found")
        # print("[Error] Failed to locate model response header")
        # return None, solution_str
    # import pdb; pdb.set_trace()
    # Extract final answer using XML-style tags
    # answer_pattern = r"<answer>(.*?)</answer>"
    # matches = list(re.finditer(answer_pattern, processed_str, re.DOTALL))
    # if not matches:
    #     # print("[Error] No valid answer tags found")
    #     return None, processed_str

    # final_answer = matches[-1].group(1).strip()
    # get the answer part after </think>
    # print("_____________")
    # print(f"processed_str: {processed_str}")
    # print("_____________")
    try:
        answer_pattern = r"<answer>(.*?)</answer>"
        matches = re.findall(answer_pattern, processed_str, re.DOTALL)
        if not matches:
            print("[Error] No valid answer tags found")
            return None, processed_str

        final_answer = matches[-1].strip()

    except:
        print("[Error] No valid answer tags found")
        return None, processed_str
    
    if not final_answer:
        print("[Error] No valid answer tags found")
        return None, processed_str

    pred_number = _extract_number_from_json(final_answer)

    return pred_number, processed_str


@ray.remote(num_cpus=1)
class CountingRewardTask:
    """
    Wrapper for the counting task.
    It validates the response structure (e.g., <think> tags) and
    then extracts a number from the assistant's answer, calculating reward using _compute_raw_reward.
    """

    def __init__(self, ground_truth_target_value: int, db_path: Optional[str] = None):
        self.ground_truth_target_value = ground_truth_target_value
        # self.db_path = db_path # Not used for counting



    def _compute_raw_reward(self, pred: Optional[int], target: int, reward_type="relative", threshold=0, sigma=1.0) -> float:
        """
        Computes a raw reward score based on prediction and target.
        """
        if pred is None:
            # This case should ideally be handled before calling _compute_raw_reward,
            # by assigning format_reward if extraction fails.
            # If it's called with pred=None, it implies extraction failed at a higher level.
            return 0.0

        error = abs(pred - target)

        if reward_type == "neg_abs":
            return float(-error)
        elif reward_type == "neg_mse":
            return float(-(error ** 2))
        elif reward_type == "relative":
            if target == 0:
                return 1.0 if pred == 0 else 0.0
            # Ensure target is not zero before division, and use abs(target) for consistent scaling
            # return 1.0 - (error / abs(target)) if abs(target) > 1e-9 else (1.0 if error == 0 else 0.0)
            if abs(target) < 1e-9:
                return 1.0 if error < 1e-9 else 0.0
            else:
                return max(0.0, min(1.0, 1.0 - (error / abs(target))))
            
        elif reward_type == "gaussian":
            if sigma == 0: # Avoid division by zero; treat as threshold match
                 return 1.0 if error == 0 else 0.0
            return math.exp(-((pred - target) ** 2) / (2 * (sigma ** 2)))
        elif reward_type == "threshold":
            return 1.0 if error <= threshold else 0.0
        else:
            raise ValueError(f"Unknown reward_type: {reward_type}")




    def compute_score(self, solution_str: str,
                    ground_truth_context_or_question: str,
                    split_str="<|im_start|>assistant",
                    ground_truth_target_value: Optional[int] = None,
                    format_reward: float = 0.1, # Reward for correct structure but unextractable/bad answer payload
                    # score: float = 1.0, # This is no longer directly used if number is extracted
                                          # _compute_raw_reward determines score for extracted numbers.
                    # Parameters for _compute_raw_reward
                    reward_type: str = "relative", # Default reward type
                    threshold: int = 0,      # Default for "threshold" (exact match for 1.0)
                    sigma: float = 1.0,        # Default for "gaussian"
        ):


        target_val = ground_truth_target_value if ground_truth_target_value is not None else self.ground_truth_target_value
        if target_val is None:
            raise ValueError("Target value for counting is not defined.")

        pred_number, processed_assistant_message = extract_solution(
            solution_str=solution_str,
            split_str=split_str
        )

        do_print = random.randint(1, 64) == 1
        # do_print = True # Uncomment for verbose debugging

        if do_print:
            print("=========================")
            print(f"Solution string (truncated): {solution_str[:300]}...")
            print("--------------------------------")
            print(f"Processed assistant message (truncated): {processed_assistant_message[:300]}...")
            print(f"Assistant answer content (after </think>): {pred_number}")
            print(f"Ground truth target value: {target_val}")
            print(f"Reward type: {reward_type}, Format reward: {format_reward}")
            print("=========================")

        is_format_correct = validate_response_structure(
            processed_assistant_message, do_print=do_print
        )

        final_score_val = 0.0 # Default to 0

        if not is_format_correct:
            if do_print:
                print("Format incorrect (e.g., missing <think> tags or wrong order). Final Score: 0")
            final_score_val = 0.0
        else:
            # Overall response structure is good. Now check the answer content.
            if pred_number is None:
                # This implies </think> was present but no content followed,
                # or extract_solution had an issue not caught by validate_response_structure.
                if do_print:
                    print("Format correct, but no answer content found after </think>. Final Score: 0")
                final_score_val = 0.0
            else:
                raw_reward = self._compute_raw_reward(
                    pred=pred_number,
                    target=target_val,
                    reward_type=reward_type,
                    threshold=threshold,
                    sigma=sigma
                )
                if do_print:
                    print(f"Number extracted: {pred_number} (target: {target_val}). Calculated raw reward ({reward_type}): {raw_reward}. Final Score: {raw_reward}")
                final_score_val = raw_reward
        print(f"reward: {final_score_val}")
        # Return three copies for consistency with an existing interface if needed
        return final_score_val, final_score_val, final_score_val

# Example Usage (Illustrative - you'd integrate this into your Ray pipeline)
if __name__ == '__main__':
    ray.init(ignore_reinit_error=True, num_cpus=2)

    print("----- COUNTING TASK TEST (using _compute_raw_reward) -----")
    target_count = 42
    counting_task_actor = CountingRewardTask.remote(ground_truth_target_value=target_count)

    solutions_to_test = {
        "Perfect (relative)": ("<|im_start|>assistant\n<think>Counted 42.</think>{\"count\": 42}", "relative", 0.1),
        "Off by 2 (relative)": ("<|im_start|>assistant\n<think>Counted 40.</think>{\"count\": 40}", "relative", 0.1),
        "Perfect (neg_abs)": ("<|im_start|>assistant\n<think>Counted 42.</think>{\"count\": 42}", "neg_abs", 0.1),
        "Off by 2 (neg_abs)": ("<|im_start|>assistant\n<think>Counted 40.</think>{\"count\": \"40\"}", "neg_abs", 0.1),
        "Perfect (threshold=0)": ("<|im_start|>assistant\n<think>Counted 42.</think>The count is 42.", "threshold", 0.1),
        "Off by 2 (threshold=0)": ("<|im_start|>assistant\n<think>Counted 40.</think>It's 40.", "threshold", 0.1),
        "Off by 2 (threshold=5)": ("<|im_start|>assistant\n<think>Counted 40.</think>{\"count\": 40}", "threshold", 0.1, 5), # threshold param for _compute_raw_reward
        "Unextractable Number": ("<|im_start|>assistant\n<think>Thinking...</think>No number here.", "relative", 0.1),
        "Bad Format (No </think>)": ("<|im_start|>assistant\n<think>Thinking... {\"count\": 42}", "relative", 0.1),
        "Perfect (gaussian s=1)": ("<|im_start|>assistant\n<think>Counted 42.</think>{\"count\": 42}", "gaussian", 0.1, 0, 1.0),
        "Off by 2 (gaussian s=1)": ("<|im_start|>assistant\n<think>Counted 40.</think>{\"count\": 40}", "gaussian", 0.1, 0, 1.0),
        "Off by 2 (gaussian s=5)": ("<|im_start|>assistant\n<think>Counted 40.</think>{\"count\": 40}", "gaussian", 0.1, 0, 5.0),


    }

    for name, params in solutions_to_test.items():
        sol_str, r_type, f_reward = params[0], params[1], params[2]
        thresh = params[3] if len(params) > 3 else 0 # Default threshold for _compute_raw_reward
        sig = params[4] if len(params) > 4 else 1.0 # Default sigma for _compute_raw_reward

        print(f"\n--- Testing: {name} (type: {r_type}, format_reward: {f_reward}, thresh: {thresh}, sigma: {sig}) ---")
        score_tuple = ray.get(counting_task_actor.compute_score.remote(
            solution_str=sol_str,
            ground_truth_context_or_question="How many items?",
            ground_truth_target_value=target_count,
            format_reward=f_reward,
            reward_type=r_type,
            threshold=thresh, # Pass through to _compute_raw_reward
            sigma=sig       # Pass through to _compute_raw_reward
        ))
        print(f"Score for '{name}': {score_tuple}")

    ray.shutdown()