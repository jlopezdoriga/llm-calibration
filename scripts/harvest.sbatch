#!/bin/bash
#SBATCH --job-name=madcal-harvest
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# The answer table for the answer-level objectives. Resubmitting resumes where it stopped.
#   sbatch scripts/harvest.sbatch [extra harvest arguments]

set -euo pipefail
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "host $(hostname) | commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m madcal.training.harvest configs/semantic_base_qwen7b_trivia.yaml \
    --n-questions 20000 --out results/answers/qwen7b_trivia_train.jsonl "$@"
