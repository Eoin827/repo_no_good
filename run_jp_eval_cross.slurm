#!/usr/bin/env bash
# 跨数据集评测：把已有的 mertcft 模型用到 datajp 的 test 上，按 50/100/150ms
# onset 容忍重算 COn/COnP/COnPOff。各模型都用自己的 val 上搜到的最优阈值（不做 jp 侧调参）。
#
# 三条臂：
#   A) Hooktheory-6924 7src pitch±1~3（MERT-v1-95M + CFT），阈值 0.75/0.55/0.10
#   B) MIR-ST500 cumulative shift3（MERT-v1-95M + CFT），阈值 0.80/0.60/0.20
#   C) MERT2 + CFT（mert2cft，MIR-ST500 3src），阈值 0.80/0.55/0.15
# 参考：jp 自己训的模型（epoch 18）在同一 test 上是 0.7747（COnP@50ms）。
#SBATCH --job-name=jp_eval_cross
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/jp_eval_cross_%j.out
#SBATCH --error=logs/jp_eval_cross_%j.err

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

MB=/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline

echo "########## A) Hooktheory-6924 7src (MERT-v1-95M), ep10 ##########"
python -u eval_multi_tolerance.py \
  --config config_jp.yaml \
  --checkpoint prev_runs/run_mert_hooktheory_6924_pitch_pm3_7src/20260720_073228_COnP/checkpoints/conp1_0.760998_epoch0010.pt \
  --split test \
  --onset 0.75 --frame 0.55 --offset 0.10 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds outputs/eval_jp_cross_hooktheory7src.json

echo "########## B) MIR-ST500 cumulative shift3 (MERT-v1-95M), ep20 ##########"
python -u eval_multi_tolerance.py \
  --config config_jp.yaml \
  --checkpoint "$MB/outputs/run_mert_cumulative_shift3_splits_v11/20260907_175409_COnP/checkpoints/last_valconp0.836907_epoch0020.pt" \
  --split test \
  --onset 0.80 --frame 0.60 --offset 0.20 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds outputs/eval_jp_cross_mirst500shift3.json

echo "########## C) MERT2 + CFT (MIR-ST500 3src), ep8 ##########"
python -u eval_multi_tolerance.py \
  --config config_jp_mert2.yaml \
  --checkpoint /public_hw/home/cit_ylju/yinlin/mert2cft/outputs/run_mert2_cft_mix_pitch_3src/20260913_145928_COnP/checkpoints/last_valconp0.934772_epoch0008.pt \
  --split test \
  --onset 0.80 --frame 0.55 --offset 0.15 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds outputs/eval_jp_cross_mert2.json
