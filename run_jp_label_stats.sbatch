#!/usr/bin/env bash
# datajp 标签序列性质统计（纯 CPU/IO，几分钟）
#SBATCH --job-name=jp_label_stats
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/jp_label_stats_%j.out
#SBATCH --error=logs/jp_label_stats_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

python -u dataset_tools/analyze_jp_labels.py
