#!/usr/bin/env bash
# One-off final held-out test eval for MIR-ST500 Arm 1 (val-best checkpoint already saved).
# Loads conp1_0.811514_epoch0024.pt, tunes thresholds on val, evaluates test ONCE.
#SBATCH --job-name=mir_final_eval
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/mir_final_eval_%j.out
#SBATCH --error=logs/mir_final_eval_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

export TRANSFORMERS_NO_TF=1
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/public_hw/home/cit_ylju/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT=/public_hw/home/cit_ylju/yinlin/mertcftjp/outputs/run_mert_7src_v11good_clean/20261124_052013_COnP/checkpoints/conp1_0.811514_epoch0024.pt

python -u final_eval_heldout.py \
  --config config_mert_7src_v11good_clean.yaml \
  --checkpoint "$CKPT"
