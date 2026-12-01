#!/bin/bash
#SBATCH --job-name=harvest_c${sc}_t${it}
#SBATCH --account=uc3m-gts_c3_cluster_1-12
#SBATCH --output=/home/jlopezdo/llm-calibration/logs/harvest_%j.out
#SBATCH --error=/home/jlopezdo/llm-calibration/logs/harvest_%j.err
#SBATCH --partition=gpu-large
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00

# Load modules and environment
module load python/3.13.11
source /home/jlopezdo/.venv/bin/activate
export HF_ENABLE_GRADIENT_CHECKPOINTING=1
export HF_HOME=/lustre/uc3m/gts_c3_cluster_1-12/jlopezdo/huggingface
export HF_HUB_OFFLINE=1

set -euo pipefail
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "host $(hostname) | commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m madcal.training.harvest configs/semantic_base_qwen7b_trivia.yaml \
    --n-questions 20000 --out results/answers/qwen7b_trivia_train.jsonl "$@"
