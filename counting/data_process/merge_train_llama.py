import pandas as pd
import glob
import random

random_seed = 42
sample_size = 15000

# 1. Find all parquet files
parquet_files = glob.glob("llama3_v2_train_counting_dataset_*.parquet")

selected_parquet_files = []
for parquet_file in parquet_files:
    if "llama3_v2_train_counting_dataset_OpenThoughts-114k-math_88120.parquet" not in parquet_file:
        selected_parquet_files.append(parquet_file)
print("Found parquet files:", selected_parquet_files)

# 2. Merge all data
all_data = []
for file in selected_parquet_files:
    print(file)
    df = pd.read_parquet(file)
    all_data.append(df)
df_all = pd.concat(all_data, ignore_index=True)
print("Total samples after merging:", len(df_all))

# 3. Group by data_source, sample up to 15k per group
sampled_dfs = []
for name, group in df_all.groupby("data_source"):
    if len(group) > sample_size:
        sampled = group.sample(n=sample_size, random_state=random_seed)
    else:
        sampled = group
    sampled_dfs.append(sampled)
    print(f"{name}: original {len(group)}, sampled {len(sampled)}")

# 4. Merge sampled data
df_sampled = pd.concat(sampled_dfs, ignore_index=True)
print("Total samples after sampling:", len(df_sampled))

shuffled_df = df_sampled.sample(frac=1, random_state=random_seed).reset_index(drop=True)

# 5. Save
shuffled_df.to_parquet("llama3_merged_sampled_4datasets_15k_each.parquet", index=False)
print("Saved to llama3_merged_sampled_4datasets_15k_each.parquet")