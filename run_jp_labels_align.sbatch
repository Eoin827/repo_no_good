#!/usr/bin/env bash
# datajp 标签段级对齐 + 完整性检查（纯 CPU / IO，几分钟）
#SBATCH --job-name=jp_labels_align
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/jp_labels_align_%j.out
#SBATCH --error=logs/jp_labels_align_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs data

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

python -u dataset_tools/align_jp_labels.py
