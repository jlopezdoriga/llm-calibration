#!/bin/bash
# Train temperature, ATS and VIPER for one objective, one job per seed.
#   bash scripts/launch_training.sh token
#   bash scripts/launch_training.sh brier --answers /path/to/answers.jsonl
# Extra arguments go to `python -m madcal.training.seeds` (e.g. --methods viper, --implicit-t).
set -euo pipefail
cd "$(dirname "$0")/.."

objective=${1:?usage: launch_training.sh OBJECTIVE [seeds.py arguments]}
shift
SEEDS=${SEEDS:-"2 75 451 1331 23312"}
MODEL=${MODEL:-qwen7b}

if [ ! -x .venv/bin/python ]; then
    echo "no .venv: run 'uv sync' in $(pwd) first" >&2
    exit 1
fi
[ -f .env ] && { set -a; source .env; set +a; }

for seed in $SEEDS; do
    sbatch --job-name="train-$objective-s$seed" scripts/train.sbatch \
        --model "$MODEL" --objective "$objective" --seeds "$seed" "$@"
done
echo "done; check with: squeue -u \$USER"
