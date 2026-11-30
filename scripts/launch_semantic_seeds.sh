#!/bin/bash
# Submit a semantic run for every head trained under results/fits, and for the base model at
# each seed. A run already stored is skipped by `madcal run` itself, so this is safe to repeat.
#   bash scripts/launch_semantic_seeds.sh [results/fits/qwen7b]
set -euo pipefail
cd "$(dirname "$0")/.."

root=${1:-results/fits}
[ -f .env ] && { set -a; source .env; set +a; }

find "$root" -name semantic.yaml | sort | while read -r config; do
    sbatch --job-name="semantic-$(echo "$config" | tr / - | sed 's/-semantic.yaml//')" \
        scripts/slurm.sbatch "$config"
done
echo "done; check with: squeue -u \$USER"
