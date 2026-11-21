#!/usr/bin/env bash
# 导出第三方评测用的 MIDI：GT + 各模型预测。
# 用 a2s_quartets_h100（唯一装了 pretty_midi 的 env；本任务不需要 torch）。
#SBATCH --job-name=jp_export_midi
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/jp_export_midi_%j.out
#SBATCH --error=logs/jp_export_midi_%j.err

set -euo pipefail

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/a2s_quartets_h100

python -u dataset_tools/export_midi_for_review.py --out export_midi
