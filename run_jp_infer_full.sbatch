#!/usr/bin/env bash
# 用 JP 训好的 MERT-CFT(ep18) 对 datajp **全量** 做推理,产出逐音符预测。
#
# 为什么要这个:现有的 export_midi 只跑了 test 的 463 段,导致
#   train 3315 段 → 有预测 244 段 (7.4%)
# 融合标签根本无从下手。这里把 train/val 也跑出来。
#
# 段名重合度实测:datajp 5439 段覆盖本地 vp_train_chroma 的 3789/4000 = 94.7%
# (两边同源于 10074_amt_v1,只是切分方式不同),所以跑 datajp 全量就够。
#
# 用法: sbatch run_jp_infer_full.sbatch [train|val|test]
#SBATCH --job-name=jp_infer_full
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/jp_infer_full_%j.out
#SBATCH --error=logs/jp_infer_full_%j.err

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

# ep18 是 test_monitor 上最好的一轮(COn 0.8146 / COnP 0.7747 / COnPOff 0.6863),
# 阈值也照抄那一轮的。
CKPT=outputs/run_mert_cft_jp/20260913_151925_COnP/checkpoints/conp1_0.774670_epoch0018.pt
SPLIT="${1:-train}"

echo "split=$SPLIT  ckpt=$CKPT"
python -u eval_multi_tolerance_full.py \
  --config config_jp.yaml \
  --checkpoint "$CKPT" \
  --split "$SPLIT" \
  --onset 0.85 --frame 0.55 --offset 0.20 \
  --tolerances 0.05,0.10,0.15 \
  --save-preds "outputs/pred_jp_${SPLIT}_ep18.json"

echo "done -> outputs/pred_jp_${SPLIT}_ep18.json"
