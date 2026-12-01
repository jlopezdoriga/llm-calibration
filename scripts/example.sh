models=("$@")
[ ${#models[@]} -eq 0 ] && models=(bert distbert roberta distilgpt2 gpt2 qwen4b qwen7b mistral phi4 llama3)
ds=("$@")
[ ${#ds[@]} -eq 0 ] && ds=(amz imdb trivia)

for ds in "${ds[@]}"; do
for md in "${models[@]}"; do
for it in 1; do
for det in 0; do
for ss in 0; do
sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=seeds_${md}_${ds}_t${it}_d${det}
#SBATCH --account=uc3m-gts_c3_cluster_1-12
#SBATCH --output=/home/jlopezdo/calibration/c3_output/seeds_${md}_${ds}_t${it}_d${det}_s${ss}_%j.out
#SBATCH --error=/home/jlopezdo/calibration/c3_output/seeds_${md}_${ds}_t${it}_d${det}_s${ss}_%j.err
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

python3 -u /home/jlopezdo/calibration/trainT_evaluate_several_seeds.py --md_lbl ${md} --ds_lbl ${ds} --implicitT ${it} --deterministic ${det} --seedID ${ss}
EOF
done; done; done; done; done