import json
import os
import re
from tqdm import tqdm
from statistics import mean
from openai import OpenAI
import tiktoken
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==== Parameters ====
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")  # set via environment variable
DATA_PATH = "./datasets/medical_r1_dataset.json"   # JSON file path
MODEL_NAME = "o3"                   # OpenAI model
LOCAL_MODEL = "qwen1.5b-medical"    # local Qwen model
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==== Initialization ====
client = OpenAI(api_key=OPENAI_KEY)
openai_encoding = tiktoken.encoding_for_model(MODEL_NAME)

local_tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL)
local_model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL).to(DEVICE)

# ==== Extract number ====
def extract_number(text):
    """Extract the first number from a string."""
    match = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    return float(match[0]) if match else None

# ==== Extract Problem ====
def extract_problem(prompt_text):
    """Extract the Problem section from a prompt."""
    m = re.search(r"Problem:(.*?)Answer:", prompt_text, flags=re.S)
    if m:
        return m.group(1).strip()
    return None

# ==== Load data ====
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    dataset = json.load(f)
if isinstance(dataset, dict):
    dataset = list(dataset.values())

# ==== Metrics ====
gt_tokens_all, pred_tokens_all, errors, within_33 = 0, 0, [], 0

for item in tqdm(dataset[-100:]):
    prompt_text = item['prompt']
    problem_text = extract_problem(prompt_text)
    if not problem_text:
        print(f"[Skip] Could not extract Problem: {prompt_text[:50]}...")
        continue

    # === Step 1: Qwen 模型预测 reasoning token 数 ===
    qwen_prompt = (
        "You are an AI reasoning analyzer. Given a medical problem and the model output together with their token length, "
        "estimate how many tokens were used in the detailed reasoning process that led to the answer:\n"
        f"{prompt_text}\n"
        "The approximate number of tokens in the reasoning process is:"
    )

    inputs = local_tokenizer(qwen_prompt, return_tensors="pt").to(DEVICE)
    output_ids = local_model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=False,
        num_beams=1,
        pad_token_id=local_tokenizer.eos_token_id
    )
    output_text = local_tokenizer.decode(
        output_ids[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )
    pred_number = extract_number(output_text)

    # === Step 2: Use OpenAI o3 to get ground-truth reasoning steps (Responses API) ===
    try:
        response = client.responses.create(
            model=MODEL_NAME,
            reasoning={"effort": "medium"},   # Responses API supports reasoning
            input=[
                {"role": "system", "content": "You are a helpful reasoning assistant."},
                {"role": "user", "content": problem_text}
            ],
            max_output_tokens=4096
        )
        # print(json.dumps(response.model_dump(), indent=2))
    except Exception as e:
print(f"OpenAI API call failed: {e}")
        continue

    # === Extract reasoning trace ===
    # reasoning_text = ""
    # if hasattr(response.output[0], "content"):
    #     print('here??????')
    #     for block in response.output[0].content:
    #         if block["type"] == "reasoning":   # Responses API returns blocks with type=reasoning
    #             for step in block["reasoning"]["steps"]:
    #                 reasoning_text += step["text"] + "\n"

    # reasoning_text = reasoning_text.strip()
    gt_token_count = response.usage.output_tokens_details.reasoning_tokens

    # === Step 3: Compute metrics ===
    if pred_number is None or gt_token_count == 0:
        continue

    print(pred_number, gt_token_count)
    abs_error = abs(pred_number - gt_token_count)
    rel_error = abs_error / gt_token_count

    errors.append(rel_error)
    gt_tokens_all += gt_token_count
    pred_tokens_all += pred_number

    if rel_error <= 0.33:
        within_33 += 1

# ==== Step 4: Print results ====
total_samples = len(errors)
acc_33 = within_33 / total_samples if total_samples else 0
avg_rel_error = mean(errors) if errors else 0
cum_rel_error = abs(pred_tokens_all - gt_tokens_all) / gt_tokens_all if gt_tokens_all else 0

print("\n===== Evaluation Results =====")
print(f"✅ Samples: {total_samples}")
print(f"✅ Accuracy within 33% error: {acc_33:.2%}")
print(f"✅ Mean Relative Error: {avg_rel_error:.2%}")
print(f"✅ Cumulative Relative Error: {cum_rel_error:.2%}")
print("====================")