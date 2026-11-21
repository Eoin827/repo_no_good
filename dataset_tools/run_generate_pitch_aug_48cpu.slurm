#!/usr/bin/env bash
#SBATCH --job-name=hk6924_pitch_aug
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --qos=user_cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=gpuh03,gpuh07,gpuh12
#SBATCH --output=/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/hooktheory_madmom_rmvpe_6924/augmentation_logs/hk6924_pitch_aug_%j.out
#SBATCH --error=/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/hooktheory_madmom_rmvpe_6924/augmentation_logs/hk6924_pitch_aug_%j.err

# The cluster exposes no CPU-named partition. Omitting --gres requests CPUs only.

set -euo pipefail

ROOT="/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/hooktheory_madmom_rmvpe_6924"
mkdir -p "${ROOT}/augmentation_logs"

source /public_hw/software/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset CUDA_VISIBLE_DEVICES || true

echo "START=$(date '+%F %T')"
echo "HOST=$(hostname)"
echo "CPUS=${SLURM_CPUS_PER_TASK:-48}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

python "${ROOT}/generate_hooktheory_pitch_aug.py" \
  --workers "${SLURM_CPUS_PER_TASK:-48}" \
  --magnitudes 1 2 3

echo "DONE=$(date '+%F %T')"
