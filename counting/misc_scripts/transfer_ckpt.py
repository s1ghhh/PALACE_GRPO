import os
import subprocess

base_dir = "/workspace/0525_zyw/3b_llama"

# find /workspace/0525_zyw/3b_llama -type f -name "*.pt" -delete

for name in os.listdir(base_dir):
    sub_path = os.path.join(base_dir, name)
    actor_path = os.path.join(sub_path, "actor")

    if os.path.isdir(sub_path) and name.startswith("global_step_") and os.path.isdir(actor_path):
        print(f"Processing: {actor_path}")
        cmd = ["python", "./scripts/model_merger.py", "--local_dir", actor_path]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error processing {actor_path}: {e}")
