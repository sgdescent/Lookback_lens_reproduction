#!/bin/bash
#SBATCH --job-name=lookback_extract
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/step01_parallel_%j.out
#SBATCH --error=logs/step01_parallel_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate your virtual environment
source /home/sakshamg/Lookback-Lens/.venv/bin/activate

# Set variables
MODEL_NAME="meta-llama/Llama-2-7b-chat-hf"
DATA_PATH="data/cnndm-1000.jsonl"
OUTPUT_PREFIX="lookback-ratio-cnndm-7b"
TOTAL_SHARDS=4

echo "Starting parallel processing with ${TOTAL_SHARDS} shards"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NODELIST"

# Run 4 processes in parallel, each on a different GPU
for i in {0..3}; do
    echo "Launching shard ${i} on GPU ${i}"
    srun --exclusive -N1 -n1 --gres=gpu:1 \
        bash -c "CUDA_VISIBLE_DEVICES=${i} python step01_extract_attns.py \
        --model-name ${MODEL_NAME} \
        --data-path ${DATA_PATH} \
        --output-path ${OUTPUT_PREFIX}-shard${i}.pt \
        --num-gpus 1 \
        --parallel \
        --total-shard ${TOTAL_SHARDS} \
        --shard-id ${i}" &
done

# Wait for all background jobs to complete
wait

echo "All shards completed!"
echo "Merging shards..."

# Merge the shards
python - <<EOF
import torch

print("Loading shards...")
all_data = []
for i in range(${TOTAL_SHARDS}):
    shard_file = f"${OUTPUT_PREFIX}-shard{i}.pt"
    print(f"Loading {shard_file}...")
    shard_data = torch.load(shard_file)
    all_data.extend(shard_data)
    print(f"  Loaded {len(shard_data)} samples")

print(f"Total samples: {len(all_data)}")
output_file = "${OUTPUT_PREFIX}.pt"
print(f"Saving to {output_file}...")
torch.save(all_data, output_file)
print("Done!")
EOF

echo "Merged output saved to ${OUTPUT_PREFIX}.pt"
echo "Job completed successfully!"

