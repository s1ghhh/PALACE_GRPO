from datasets import load_dataset
from transformers import AutoTokenizer

# Initialize the tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# Load the parquet dataset
dataset = load_dataset("parquet", data_files="/workspace/0525_zyw/verl/counting/mk_data/counting_dataset_qwen25_max2048.parquet")

# Select the 'train' split
data = dataset["train"]

# Record samples that exceed 2048 tokens
long_items = []

for idx, example in enumerate(data):
    prompt = example.get("prompt", "")
    tokens = tokenizer(prompt, truncation=False, return_tensors="pt")
    input_len = tokens.input_ids.shape[1]

    if input_len > 2048:
        long_items.append({"index": idx, "length": input_len, "prompt": prompt})

print(f"Found {len(long_items)} items with more than 2048 tokens.")

# Optional: save results to a JSON file
import json
with open("long_prompts.json", "w", encoding="utf-8") as f:
    json.dump(long_items, f, ensure_ascii=False, indent=2)