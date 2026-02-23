from verl import DataProto
# from counting.verl.utils.reward_score.counting_utils import CountingTask # Your old import
# Replace with the new task class. Assuming it's in a file named 'counting_reward_task.py'
# and the class is named CountingRewardTask
from counting.verl.utils.reward_score.counting_utils import CountingRewardTask

import torch
import ray
import gc
import time
from tqdm import tqdm
from typing import Optional # Added for type hinting

class CountingManager:
    """The reward manager for counting-based tasks, adapted for CountingRewardTask."""

    def __init__(self, tokenizer, num_examine, compute_score=None, num_ray_instance=32, timeout=6,
                 # New parameters for CountingRewardTask defaults
                 default_format_reward: float = 0.1,
                 default_reward_type: str = "relative",
                 default_threshold: int = 0,
                 default_sigma: float = 1.0
                 ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        # self.compute_score = compute_score # This seems unused if we always call the remote method
        self.num_ray_instance = num_ray_instance
        self.timeout = timeout

        # Store defaults for compute_score parameters
        self.default_format_reward = default_format_reward
        self.default_reward_type = default_reward_type
        self.default_threshold = default_threshold
        self.default_sigma = default_sigma


    def data_prepare(self, data_item):
        prompt_ids = data_item.batch['prompts']
        prompt_length = prompt_ids.shape[-1]
        # Ensure prompt_length is not out of bounds for attention_mask
        actual_prompt_len_in_mask = min(prompt_length, data_item.batch['attention_mask'].shape[0])
        valid_prompt_length = data_item.batch['attention_mask'][:actual_prompt_len_in_mask].sum()
        valid_prompt_ids = prompt_ids[-valid_prompt_length:]

        response_ids = data_item.batch['responses']
        # Ensure attention_mask indexing is safe
        if data_item.batch['attention_mask'].shape[0] > actual_prompt_len_in_mask:
            valid_response_length = data_item.batch['attention_mask'][actual_prompt_len_in_mask:].sum()
        else:
            valid_response_length = 0 # Or handle as an error if response is expected
        valid_response_ids = response_ids[:valid_response_length]


        sequences = torch.cat((valid_prompt_ids, valid_response_ids))
        sequences_str = self.tokenizer.decode(sequences)

        # This is the target integer value for counting
        ground_truth_target_val = data_item.non_tensor_batch['ground_truth']
        split_str = data_item.non_tensor_batch['split_str']

        # What is the context/question? If not available, use a placeholder.
        # For now, let's assume it might be in 'extra_info' or use a default.
        # You might need to adjust this based on your DataProto structure.
        question_context = data_item.non_tensor_batch.get('question', "Counting question") # Example
        if 'extra_info' in data_item.non_tensor_batch and 'question' in data_item.non_tensor_batch['extra_info']:
            question_context = data_item.non_tensor_batch['extra_info']['question']


        return sequences_str, ground_truth_target_val, question_context, split_str, valid_response_length

    def __call__(self, data: DataProto):

        # import debugpy
        # try:
        #     debugpy.listen(8201)
        #     print("Waiting for debugger attach")
        #     debugpy.wait_for_client()
        # except Exception as e:
        #     print(e)
        if 'rm_scores' in data.batch and data.batch['rm_scores'] is not None: # check if not None
            return data.batch['rm_scores']

        num_instances_to_use = min(self.num_ray_instance, len(data))
        if num_instances_to_use == 0:
            return torch.zeros_like(data.batch['responses'], dtype=torch.float32) # Handle empty data

        # Ensure per_ray_data_num is at least 1 if num_instances_to_use > 0
        per_ray_data_num = max(1, len(data) // num_instances_to_use)


        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        ray_instances: list[Optional[ray.actor.ActorHandle]] = [None] * num_instances_to_use # Type hint
        # ray_based_old_answer = [None] * num_instances_to_use # This logic seems complex, consider simplifying if possible.
                                                            # If it's for caching actors based on db_id or similar,
                                                            # for counting it might always be the same actor type.
                                                            # For now, I'll keep the structure but note it.

        # For counting, the 'ground_truth_target_value' changes per item, so actors are re-created per item.
        # This seems inefficient. Ideally, actors are more generic and get the target_value via compute_score.
        # Let's assume CountingRewardTask is initialized with a general config,
        # and ground_truth_target_value is passed to compute_score.

        # Re-thinking actor initialization:
        # CountingRewardTask's __init__ takes `ground_truth_target_value`.
        # If this `ground_truth_target_value` changes for each data item processed by an actor instance,
        # then the actor needs to be re-created for each item, or its state updated.
        # The `compute_score` method *also* takes `ground_truth_target_value`.
        # This is redundant. Let's simplify: CountingRewardTask doesn't need GT in __init__.

        # --- MODIFICATION TO CountingRewardTask (conceptual) ---
        # class CountingRewardTask:
        #     def __init__(self, db_path: Optional[str] = None): # No ground_truth_target_value here
        #         pass
        #     def compute_score(self, ..., ground_truth_target_value: int, ...):
        #         # uses the passed ground_truth_target_value
        # --- END MODIFICATION ---
        # For now, I'll proceed assuming your CountingRewardTask takes it in __init__ and compute_score overrides it.
        # Or, I will modify the manager to create actors once.

        # Simpler actor creation: create once, reuse.
        if ray_instances[0] is None:
            print(f"Initializing {num_instances_to_use} CountingRewardTask actors...")
            for j in range(num_instances_to_use):
                # Initialize actor without specific ground truth, it will be passed in compute_score
                # This requires CountingRewardTask.__init__ to NOT require ground_truth_target_value.
                # If it DOES require it, then the actor creation loop inside `i` is needed.
                # For now, let's assume we can initialize generically.
                # If CountingRewardTask's __init__ requires ground_truth_target_value,
                # the current loop structure in your original code is more appropriate,
                # but it's inefficient for counting if actors are simple.

                # OPTION 1: Actor needs GT in __init__ (as per your current manager structure)
                # This means actors are recreated often if the GT for the *actor's identity* changes
                # For Counting, this 'identity' GT might not make sense.
                # Let's stick to your manager's original re-creation logic for now, assuming it's needed.

                # OPTION 2: Actor is generic, GT passed to compute_score (More efficient for simple counting)
                # If using this option, create actors once outside the loop.
                # For now, sticking to your provided structure that implies actors might be specific.
                pass # Actor creation moved inside the loop as per your original structure logic


        for i in tqdm(range(per_ray_data_num), desc='CountingManager'):
            # Actor recreation logic based on 'extra_info.answer' (this seems like a db_id or fixed problem key)
            # For a simple counting task where each item has a different target, this might mean
            # creating an actor for *each item* if 'extra_info.answer' changes for each.
            # This part needs careful review based on what 'extra_info.answer' represents.
            # If it's NOT a stable key for reusing an actor setup, then actors should be generic.

            # Let's assume 'extra_info.answer' is some kind of problem identifier
            # that dictates the *type* or *fixed parameters* of the counting task actor.
            # And data[...]['ground_truth'] is the specific target for *this instance* of the problem.

            current_batch_data_indices = [j * per_ray_data_num + i for j in range(num_instances_to_use)]
            if any(idx >= len(data) for idx in current_batch_data_indices): # Ensure we don't go out of bounds
                break


            # Check if actor re-initialization is needed (based on your original logic)
            # This condition implies 'extra_info.answer' is a key for the actor's configuration.
            # For CountingRewardTask, the main config is the target_value.
            # If this target_value is what 'extra_info.answer' represents, then this makes sense.
            # If 'ground_truth' in data_prepare is the actual target, then this is more complex.

            # Simplification: Let's assume ground_truth_target_value is passed to compute_score.
            # And CountingRewardTask is initialized generically once.
            if ray_instances[0] is None: # Initialize actors if not already done
                print("Initializing Ray actors for CountingManager...")
                for k_init in range(num_instances_to_use):
                    # The ground_truth for init here is tricky.
                    # If it's just a placeholder, fine. If actor state depends on it, it's an issue.
                    # My CountingRewardTask takes ground_truth_target_value.
                    # Let's assume it's okay to pass a dummy value or the first item's value for init,
                    # and the actual target is given in compute_score.
                    # This assumes CountingRewardTask's __init__ can take an optional/dummy GT
                    # or that compute_score's GT overrides __init__'s.
                    # The CLEANEST is that __init__ takes NO GT, and compute_score takes the actual GT.
                    # For this adaptation, I'll assume CountingRewardTask.__init__ can take a GT.
                    actor_init_gt = data[k_init * per_ray_data_num + i].non_tensor_batch['ground_truth']
                    ray_instances[k_init] = CountingRewardTask.remote(
                        ground_truth_target_value=actor_init_gt # Or a placeholder if GT not needed for actor state
                    )
                    # NO launch_env for CountingRewardTask
                    # ray.get(ray_instances[j].launch_env.remote()) # REMOVE THIS LINE

            all_tasks = []
            valid_length_list = []
            for j in range(num_instances_to_use):
                data_idx = j * per_ray_data_num + i
                if data_idx >= len(data): continue # Should be caught by earlier check too

                data_item = data[data_idx]
                sequences_str, ground_truth_target_val, question_context, split_str, valid_length = self.data_prepare(data_item)
                valid_length_list.append(valid_length)

                # print(f"Submitting task for item {data_idx}: target_val={ground_truth_target_val}, seq_str='{sequences_str[:50]}...'")

                # Ensure ray_instances[j] is not None
                if ray_instances[j] is None:
                    # This case should ideally be handled by robust initialization
                    # For now, re-initialize if it's None, but this indicates a logic flaw elsewhere
                    print(f"Warning: ray_instance[{j}] is None. Re-initializing. This might be slow.")
                    actor_init_gt = data[data_idx].non_tensor_batch['ground_truth']
                    ray_instances[j] = CountingRewardTask.remote(ground_truth_target_value=actor_init_gt)


                all_tasks.append(ray_instances[j].compute_score.remote(
                    solution_str=sequences_str,
                    ground_truth_context_or_question=question_context, # The question/context string
                    split_str=split_str,
                    ground_truth_target_value=ground_truth_target_val, # The actual target number
                    format_reward=self.default_format_reward, # Use manager's default
                    reward_type=self.default_reward_type,     # Use manager's default (can be overridden if in data_item)
                    threshold=self.default_threshold,         # Use manager's default
                    sigma=self.default_sigma                  # Use manager's default
                ))

            start_time = time.time()
            # tmp_scores = [] # Not strictly needed if only writing to reward_tensor
            for j in range(num_instances_to_use):
                if j >= len(all_tasks): continue # Safety check if fewer tasks were added

                try:
                    current_time = time.time()
                    remaining_timeout = self.timeout - (current_time - start_time)
                    if remaining_timeout <= 0: remaining_timeout = 0.001 # Ensure positive timeout

                    # compute_score now returns (score, score, score)
                    score_tuple = ray.get(all_tasks[j], timeout=remaining_timeout)
                    # print(f"score_tuple: {score_tuple}")
                    score = score_tuple[0] # Take the first element
                except ray.exceptions.RayTaskError as e:
                    print(f"Ray task failed for task {j}: {e}")
                    score = 0.0 # Or some other penalty
                except ray.exceptions.GetTimeoutError:
                    print(f"Task {j} timed out. Cancelling.")
                    ray.cancel(all_tasks[j])
                    score = 0.0 # Or some other penalty for timeout
                except Exception as e:
                    print(f"An unexpected error occurred while getting task {j} result: {e}")
                    # It's good to cancel the task if it's still running and an error occurred
                    if not all_tasks[j]._is_cancelled(): # type: ignore
                        try:
                            ray.cancel(all_tasks[j])
                        except Exception as cancel_e:
                            print(f"Error cancelling task {j}: {cancel_e}")
                    score = 0.0


                # tmp_scores.append(score) # If you need this list for something
                data_idx = j * per_ray_data_num + i
                if data_idx < len(data) and valid_length_list[j] > 0 : # Check index and valid_length
                    reward_tensor[data_idx, valid_length_list[j] - 1] = score
                elif data_idx < len(data) and valid_length_list[j] == 0 and score != 0.0:
                     # Handle cases with zero valid length but non-zero score (e.g. if score is penalty)
                     # Or, if valid_length is 0, perhaps the score should always be 0 or a penalty
                     # For now, just log if this happens and score is not 0
                     print(f"Warning: Item {data_idx} has valid_response_length 0, but score is {score}. Not assigning to tensor.")


            # print(f"Batch {i+1}/{per_ray_data_num}, current total reward: {reward_tensor.sum()}")

        print(f"Finished processing. Final total reward: {reward_tensor.sum()}")

        for j in range(num_instances_to_use):
            if ray_instances[j] is not None:
                ray.kill(ray_instances[j])
        # ray_instances = None # Not needed, list will be garbage collected
        # ray_based_old_answer = None
        gc.collect()

        return reward_tensor