#!/usr/bin/env bash
# Arm 1: MERT-CFT 7src pitch aug, CLEAN protocol (splits_v11good, leak-free trainer).
# Trainer: mertcftjp/train_conp_v6_0415.py  (val-only selection; test evaluated once post-loop)
# Config:  mertcftjp/config_mert_7src_v11good_clean.yaml
#
# 3h job cap vs 1300 epochs: this launcher auto-resumes. On each sbatch it looks for the
# most recent prior run subdir under run_dir, finds the newest 'last.pt'-style checkpoint
# there, and passes --resume so training continues from that epoch into a new timestamped
# subdir. Submit repeatedly until the final held-out test eval row appears.
#SBATCH --job-name=mert_7src_clean
#SBATCH --partition=NV_H100
#SBATCH --account=cit_ylju
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIAH10080GBHBM3:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/mert_7src_clean_%j.out
#SBATCH --error=logs/mert_7src_clean_%j.err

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

CONFIG=config_mert_7src_v11good_clean.yaml
RUN_BASE=/public_hw/home/cit_ylju/yinlin/mertcftjp/outputs/run_mert_7src_v11good_clean

python - <<'PY'
import sys, torch, transformers
print("python", sys.executable, flush=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, flush=True)
print("transformers", transformers.__version__, flush=True)
print("cuda_available", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), flush=True)
PY

# --- auto-resume discovery ---
# Find the most recent *_COnP subdir under RUN_BASE that contains a usable last checkpoint.
# Checkpoint filename pattern: last_valconp{score}_epoch{N:04d}.pt  (build_checkpoint_filename)
RESUME_ARG=""
if [ -d "$RUN_BASE" ]; then
    # newest subdir first
    while IFS= read -r sub; do
        [ -z "$sub" ] && continue
        # newest last checkpoint: pick highest epoch embedded in the filename
        ckpt=$(find "$sub/checkpoints" -maxdepth 1 -name 'last_valconp*_epoch*.pt' 2>/dev/null | \
               sed -E 's#.*epoch([0-9]+)\.pt#\1\t&#' | sort -t$'\t' -k1,1n | tail -1 | cut -f2)
        if [ -n "$ckpt" ] && [ -f "$ckpt" ]; then
            RESUME_ARG="--resume $ckpt"
            echo "[launcher] resuming from $ckpt (in $sub)" | tee -a logs/resume_chain.log
            break
        fi
    done < <(find "$RUN_BASE" -maxdepth 1 -mindepth 1 -type d -name '*_COnP' | sort -r)
fi
if [ -z "$RESUME_ARG" ]; then
    echo "[launcher] no prior checkpoint found — starting fresh run" | tee -a logs/resume_chain.log
fi

python -u train_conp_v6_0415.py --config "$CONFIG" $RESUME_ARG
