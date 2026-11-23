#!/bin/bash
# Semantic runs of the VAE head, seeds 1 and 2 for Brier, NLL and answer NLL, on TriviaQA.
# Run from anywhere: bash scripts/launch_vae_seeds.sh
set -uo pipefail
cd "$(dirname "$0")/.."

FITS=/lustre/uc3m/gts_c3_cluster_1-12/laurenga/llm-calibration/results/fits

if [ ! -x .venv/bin/madcal ]; then
    echo "no .venv/bin/madcal: run 'uv sync' in $(pwd) first" >&2
    exit 1
fi

while read -r name fit sha; do
    checkpoint="$FITS/$fit/checkpoint.pt"
    if [ ! -r "$checkpoint" ]; then
        echo "SKIP $name: cannot read $checkpoint" >&2
        continue
    fi
    config="configs/semantic_vae_${name}_qwen7b_trivia.yaml"
    cat > "$config" <<EOF
model:
  name: calibrated_transformers
  model_id: Qwen/Qwen2.5-7B-Instruct
  variant: vae
  dtype: float16
  batch_size: 8
  vae_checkpoint: $checkpoint
  vae_sha256: $sha
  mc_samples: 5
benchmark:
  name: trivia_qa
  n_questions: 2000
semantic:
  n_samples: 10
  max_tokens: 16
seed: 0
chunk_size: 100
output_root: results
EOF
    if [ -f .env ]; then
        scripts/submit_slurm.sh "$config"
    else
        sbatch scripts/slurm.sbatch "$config"
    fi
done <<'RUNS'
brier_s1 2c3ae018ece56438 6de5a44ee433a1f66864acfa1357365c2f31d095245be36101e5443a2e3f7441
brier_s2 86e5ef139f271afe cecfeb0eb646b0a25483ee8923167655f352b5908830acc42d733e8e8dda60e6
nll_s1 82974eb12dced689 6753802a96c1f0702ea852f712726451877dd49ba23af125997ffb99b5d87c15
nll_s2 08bc4aef09caa32a 7cc8aefd3c3fae5fd4350b7048772ae9eb480602cdf5188b2b6f5c3caf72f114
answer_nll_s1 084a18daa57eece6 257bd867c03a95cb7fa4cd875b45f75af7af737b67486f344d48d1950e03100b
answer_nll_s2 e6fb14833141a887 ce1675ff2d18e3b257a902c19d84fabe1b8016b4c9f32dd0aacaa4d66aed26f2
RUNS

echo "done; check with: squeue -u \$USER"
