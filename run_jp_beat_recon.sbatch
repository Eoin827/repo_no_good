#!/usr/bin/env bash
# datajp 延音/连音判据检查（绕过 conda activate，直接用 env 的 python）
#SBATCH --job-name=jp_beat_recon
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/jp_beat_recon_%j.out
#SBATCH --error=logs/jp_beat_recon_%j.err

cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs
PY=/public_hw/home/cit_ylju/conda_envs/a2s_quartets_h100/bin/python
echo "python: $PY"; "$PY" -c "import sys, pretty_midi; print('py', sys.version.split()[0], 'pretty_midi ok', flush=True)" || echo "IMPORT FAILED"
"$PY" -u dataset_tools/check_beat_reconstruction.py
