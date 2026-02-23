import pandas as pd
import pandas as pd

# Show all columns without truncation
pd.set_option('display.max_columns', None)

# Show all rows (no effect on head(), but useful for full DataFrame display)
pd.set_option('display.max_rows', None)

# Do not truncate column content
pd.set_option('display.max_colwidth', None)

# Set max display width to prevent line wrapping
pd.set_option('display.width', 1000)
# 读取 parquet 文件（自动识别使用的 engine，比如 pyarrow 或 fastparquet）
df = pd.read_parquet("/workspace/0525_zyw/verl/counting/mk_data/llama3_v2_test_counting_dataset_Medical-R1-Distill-Data_1000.parquet", engine="auto")

print(df.shape)
print(df.columns)
# 查看前几条数据
print(df.loc[0])  # show first row; use df.head(N) to see N rows
for i, row in df.iterrows():
    print(f"Row {i}:\n{row['prompt']}\n---")
    if i > 1:  # only print the first few rows
        break
