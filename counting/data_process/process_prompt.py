
import pandas as pd
import pyarrow.parquet as pq

# Define input and output file paths
input_path = '/workspace/0525_zyw/verl/counting/mk_data/llama3_merged_sampled_4datasets_15k_each.parquet'
output_path = '/workspace/0525_zyw/verl/counting/mk_data/llama3_merged_sampled_4datasets_15k_each_processed.parquet'

# Read the parquet file
df = pd.read_parquet(input_path)

# Define a function to process the prompt string
def remove_think_tag(prompt):
    if prompt.endswith('<think>'):
        return prompt[:-len('<think>')]
    return prompt

# Apply the function to the 'prompt' column
df['prompt'] = df['prompt'].apply(remove_think_tag)

# Save the processed DataFrame to a new parquet file
df.to_parquet(output_path)

print(f"Done. File saved to: {output_path}") 