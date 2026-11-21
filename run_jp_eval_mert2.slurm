#!/usr/bin/env bash
# 单独重跑跨数据集评测的 C 臂：mert2cft（MERT2 + CFT，MIR-ST500 3src，epoch 8）
# 在 datajp test 上按 50/100/150ms onset 容忍评测。
# 首次提交（174944）时 mertcftjp/model.py 被还原成旧版，MERT2 的梅尔前端没有
# _freeze_parameters() 导致 AttributeError；已把 mert2cft 的双兼容 model.py 同步过来。
#SBATCH --job-name=jp_eval_mert2
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/jp_eval_mert2_%j.out
#SBATCH --error=logs/jp_eval_mert2_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs outputs

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

export TRANSFORMERS_NO_TF=1
export USE_TF=0
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/public_hw/home/cit_ylju/.cache/huggingface
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u eval_multi_tolerance.py \
  --config config_jp_mert2.yaml \
  --checkpoint /public_hw/home/cit_ylju/yinlin/mert2cft/outputs/run_mert2_cft_mix_pitch_3src/20260913_145928_COnP/checkpoints/last_valconp0.934772_epoch0008.pt \
  --split test \
  --onset 0.80 --frame 0.55 --offset 0.15 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds outputs/eval_jp_cross_mert2.json
