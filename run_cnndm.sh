#!/bin/bash
#SBATCH --job-name=extract_cnndm
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=6:00:00
#SBATCH --output=logs/extract_cnndm_%j.out
#SBATCH --error=logs/extract_cnndm_%j.err

mkdir -p logs
source /home/sakshamg/Lookback-Lens/.venv/bin/activate

echo "Starting CNN/DM dataset extraction"
echo "Job ID: $SLURM_JOB_ID"
echo "Started at: $(date)"

python step01_extract_attns.py \
    --model-name meta-llama/Llama-2-7b-chat-hf \
    --data-path data/cnndm-1000.jsonl \
    --output-path lookback-ratio-cnndm-7b.pt \
    --num-gpus 4 \
    --max-input-length 1900

echo "Finished at: $(date)"

