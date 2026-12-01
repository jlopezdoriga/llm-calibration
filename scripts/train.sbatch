#!/bin/bash
#SBATCH --account=uc3m-gts_c3_cluster_1-12
#SBATCH --partition=gpu-large
#SBATCH --job-name=madcal-train
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$(pwd)/.cache/huggingface"

echo "host $(hostname) | commit $(git rev-parse --short HEAD) | args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -m madcal.training.seeds --num-proc "${SLURM_CPUS_PER_TASK:-4}" "$@"
