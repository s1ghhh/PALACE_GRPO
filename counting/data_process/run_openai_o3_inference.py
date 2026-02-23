import os
import re
import json
import argparse
import pandas as pd
from openai import OpenAI
from tqdm import tqdm

def extract_problem_from_template(template_text: str) -> str:
    """
    Extract the content between <Problem> and </Problem> tags from a template string.
    """
    try:
        start_tag = "<Problem>\n"
        end_tag = "</Problem>"
        
        start_index = template_text.find(start_tag)
        if start_index == -1:
            return None
            
        end_index = template_text.find(end_tag, start_index)
        if end_index == -1:
            return None
            
        # Extract text between the tags
        problem_content = template_text[start_index + len(start_tag):end_index]
        return problem_content.strip()
        
    except Exception:
        return None

def main(args):
    """
    Main function: run inference on a dataset and save results incrementally.
    """
    # 1. Load OpenAI API key from environment
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: please set the OPENAI_API_KEY environment variable first.")
        print("export OPENAI_API_KEY='your_key_here'")
        return
    
    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:
        print(f"Failed to initialize OpenAI client: {e}")
        return

    # 2. Load parquet dataset
    try:
        df = pd.read_parquet(args.input_file)
        print(f"Loaded {len(df)} records from {args.input_file}.")
    except Exception as e:
        print(f"Failed to read parquet file {args.input_file}: {e}")
        return
    
    if args.limit:
        df = df.head(args.limit)
        print(f"Limiting to the first {args.limit} records.")

    # Check already-processed IDs to support resuming
    processed_ids = set()
    if os.path.exists(args.output_file):
        try:
            with open(args.output_file, 'r', encoding='utf-8') as f_in:
                for line in f_in:
                    try:
                        processed_ids.add(json.loads(line)['id'])
                    except (json.JSONDecodeError, KeyError):
                        continue  # skip malformed lines
            if processed_ids:
                print(f"Found {len(processed_ids)} already-processed IDs; they will be skipped.")
        except Exception as e:
            print(f"Warning: failed to read existing output file: {e}.")

    # Open output file in append mode for incremental writing
    try:
        output_file_handle = open(args.output_file, 'a', encoding='utf-8')
    except IOError as e:
        print(f"Error: cannot open output file {args.output_file} for writing: {e}")
        return
    
    # 3. Iterate over dataset, call OpenAI API, and save results
    count = 0
    print(f"Starting inference with model '{args.model_name}'...")
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Processing items"):
        item_id = row.get("ids", f"row_{index}")

        count += 1
        if count < 120:
            continue

        # 如果ID已处理，则跳过
        if item_id in processed_ids:
            continue

        # 新增：检查 ground_truth 值
        ground_truth_value = row.get("ground_truth")
        if ground_truth_value is not None and ground_truth_value >= 10000:
            # 使用 continue 跳过当前循环的剩余部分
            continue

        full_template_from_file = row.get("prompt")
        
        if not full_template_from_file:
            print(f"Warning: empty prompt for ID {item_id}, skipping.")
            continue
            
        problem_text = extract_problem_from_template(full_template_from_file)
        if not problem_text:
            print(f"Warning: could not extract problem from prompt for ID {item_id}, skipping.")
            continue
        
        try:
            # 调用 OpenAI API 让模型解决问题
            # 注意：已从 client.responses.create 切换到 client.chat.completions.create
            # 这是为了解决 'OpenAI' object has no attribute 'responses' 的错误。
            # 这也意味着我们无法再获取 detailed reasoning_tokens vs answer_tokens。
            # print(problem_text)
            response = client.chat.completions.create(
                model=args.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful math assistant. Solve the following problem."},
                    {"role": "user", "content": problem_text}
                ],
                max_completion_tokens=20480
            )

            # 4. 构造并保存该条记录的结果
            result_data = {
                "id": item_id,
                "problem_text_sent_to_api": problem_text,
                "openai_response": response.model_dump(),
                "metadata": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                "original_data": row.to_dict()
            }
            # 立即写入并刷新缓冲区
            output_file_handle.write(json.dumps(result_data) + '\n')
            output_file_handle.flush()

        except Exception as e:
            print(f"OpenAI API call failed for ID {item_id}: {e}")
            continue

    # 5. 关闭文件
    output_file_handle.close()
    print(f"\nDone. Results saved incrementally to {args.output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on a dataset using an OpenAI model and record detailed metadata.")
    
    parser.add_argument(
        "--input_file", 
        type=str, 
        default="/workspace/0525_zyw/verl/counting/mk_data/v2_test_counting_dataset_OpenR1-Math-220k_1000.parquet",
        help="Path to the input parquet dataset file."
    )
    parser.add_argument(
        "--output_file", 
        type=str, 
        default="o3_inference_results.jsonl",
        help="Path to the output JSONL file (supports incremental writing and resuming)."
    )
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="o3",
        help="Name of the OpenAI model to call."
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=None,
        help="Limit the number of rows processed (useful for testing)."
    )
    
    args = parser.parse_args()
    main(args) 