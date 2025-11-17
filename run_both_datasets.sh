#!/bin/bash
#SBATCH --job-name=extract_both
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=logs/extract_both_%j.out
#SBATCH --error=logs/extract_both_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate your virtual environment
source /home/sakshamg/Lookback-Lens/.venv/bin/activate

echo "Starting sequential extraction for both datasets"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "=========================================="

# Job 1: NQ dataset - use all 4 GPUs
echo "[1/2] Starting NQ dataset extraction (using 4 GPUs)..."
echo "Started at: $(date)"
python step01_extract_attns.py \
    --model-name meta-llama/Llama-2-7b-chat-hf \
    --data-path data/nq-open-10_total_documents_gold_at_4.jsonl \
    --output-path lookback-ratio-nq-7b.pt \
    --num-gpus 4 \
    --max-input-length 1900

NQ_EXIT=$?
echo "NQ extraction completed with exit code: $NQ_EXIT"
echo "Finished at: $(date)"

if [ $NQ_EXIT -ne 0 ]; then
    echo "✗ NQ extraction failed! Stopping here."
    exit 1
fi

echo "=========================================="

# Job 2: CNN/DM dataset - use all 4 GPUs
echo "[2/2] Starting CNN/DM dataset extraction (using 4 GPUs)..."
echo "Started at: $(date)"
python step01_extract_attns.py \
    --model-name meta-llama/Llama-2-7b-chat-hf \
    --data-path data/cnndm-1000.jsonl \
    --output-path lookback-ratio-cnndm-7b.pt \
    --num-gpus 4 \
    --max-input-length 1900

CNNDM_EXIT=$?
echo "CNN/DM extraction completed with exit code: $CNNDM_EXIT"
echo "Finished at: $(date)"

echo "=========================================="
if [ $NQ_EXIT -eq 0 ] && [ $CNNDM_EXIT -eq 0 ]; then
    echo "✓ Both extractions completed successfully!"
    echo "Output files:"
    echo "  - lookback-ratio-nq-7b.pt"
    echo "  - lookback-ratio-cnndm-7b.pt"
else
    echo "✗ One or more extractions failed!"
    exit 1
fi

echo "=========================================="
echo "Job completed at: $(date)"

