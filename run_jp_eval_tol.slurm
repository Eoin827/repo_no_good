#!/usr/bin/env bash
# datajp test 评测：一次解码，按 50/100/150ms onset 容忍重算 COn/COnP/COnPOff。
# 阈值取该 checkpoint 对应 epoch 在 val 上搜到的最优值（test monitor 同步记录）。
#SBATCH --job-name=mert_jp_eval_tol
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/mert_jp_eval_tol_%j.out
#SBATCH --error=logs/mert_jp_eval_tol_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs outputs

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

export TRANSFORMERS_NO_TF=1
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/public_hw/home/cit_ylju/.cache/huggingface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT=outputs/run_mert_cft_jp/20260913_151925_COnP/checkpoints/last_valconp0.766284_epoch0018.pt

python -u eval_multi_tolerance.py \
  --config config_jp.yaml \
  --checkpoint "$CKPT" \
  --split test \
  --onset 0.85 --frame 0.55 --offset 0.20 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds outputs/eval_jp_ep18_test_tol.json
