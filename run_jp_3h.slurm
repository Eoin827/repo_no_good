#!/usr/bin/env bash
# datajp 正式训练（MERT-v1-95M + CFT，单源，3h 时限；跨作业续训用 --resume）
#SBATCH --job-name=mert_jp_3h
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/mert_jp_3h_%j.out
#SBATCH --error=logs/mert_jp_3h_%j.err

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

python -u train_conp_v6_0415.py --config config_jp.yaml
