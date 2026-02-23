export OPENAI_API_KEY="${OPENAI_API_KEY}"

python run_openai_o3_inference.py \
    --input_file "/workspace/0525_zyw/verl/counting/mk_data/llama3_v2_test_counting_dataset_OpenR1-Math-220k_1000.parquet" \
    --output_file "my_results.jsonl" \
    --limit 220