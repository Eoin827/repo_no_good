#!/usr/bin/env bash
# datajp 延音/连音判据检查（绕过 conda activate，直接用 env 的 python）
#SBATCH --job-name=jp_sp_boundary
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/jp_sp_boundary_%j.out
#SBATCH --error=logs/jp_sp_boundary_%j.err

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs
PY=/public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121/bin/python
"$PY" -u dataset_tools/check_same_pitch_boundary.py
