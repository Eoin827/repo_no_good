#!/usr/bin/env bash
# auto_resubmit.sh — cron-driven auto-resubmit for a clean-protocol training arm.
#
# Guards:
#   1. If a job with this --job-name is already RUNNING or PENDING, skip (don't stack).
#   2. If the run already produced [FINAL TEST HELD-OUT] (training done), stop resubmitting.
#   3. Otherwise, sbatch the slurm and log the new job id.
#
# Usage: auto_resubmit.sh <job_name> <slurm_path> <run_base> <log_glob>
#   job_name   : the #SBATCH --job-name value (used to find the running job in squeue)
#   slurm_path : absolute path to the .slurm launcher
#   run_base   : absolute path to the outputs/<run_dir> (where timestamped *_COnP subdirs live)
#   log_glob   : absolute glob for the slurm stdout logs (e.g. /path/logs/mert_7src_clean_*.out)
#
# Designed for cron: absolute paths only, no env assumptions.

set -u

SB=/opt/gridview/slurm-2.3.3/bin
LOG=/public_hw/home/cit_ylju/yinlin/mertcftjp/logs/auto_resubmit.log

JOB_NAME="$1"
SLURM_PATH="$2"
RUN_BASE="$3"
LOG_GLOB="$4"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(ts)] === checking arm: $JOB_NAME ===" >> "$LOG"

# Guard 1: is a job with this name already RUNNING or PENDING?
RUNNING=$("$SB/squeue" -u "$USER" -h -o "%T" -n "$JOB_NAME" 2>/dev/null | grep -E 'RUNNING|PENDING' | head -1)
if [ -n "$RUNNING" ]; then
    echo "[$(ts)]   SKIP: job '$JOB_NAME' already $RUNNING in queue" >> "$LOG"
    exit 0
fi

# Guard 2: did the run already finish? Look for FINAL TEST HELD-OUT in the newest test_monitor.txt
# under run_base, AND in the newest matching .out log.
NEWEST_TM=""
if [ -d "$RUN_BASE" ]; then
    NEWEST_TM=$(find "$RUN_BASE" -maxdepth 2 -name 'test_monitor.txt' 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1)
fi
if [ -n "$NEWEST_TM" ] && grep -q 'final_heldout' "$NEWEST_TM" 2>/dev/null; then
    echo "[$(ts)]   DONE: '$JOB_NAME' produced final_heldout in $NEWEST_TM — not resubmitting" >> "$LOG"
    exit 0
fi
NEWEST_OUT=$(ls -t $LOG_GLOB 2>/dev/null | head -1)
if [ -n "$NEWEST_OUT" ] && grep -q 'FINAL TEST HELD-OUT' "$NEWEST_OUT" 2>/dev/null; then
    echo "[$(ts)]   DONE: '$JOB_NAME' has FINAL TEST HELD-OUT in $NEWEST_OUT — not resubmitting" >> "$LOG"
    exit 0
fi

# No guard tripped — resubmit.
cd "$(dirname "$SLURM_PATH")" || { echo "[$(ts)]   ERR: cannot cd to $(dirname "$SLURM_PATH")" >> "$LOG"; exit 1; }
OUT=$("$SB/sbatch" "$SLURM_PATH" 2>&1)
RC=$?
echo "[$(ts)]   sbatch rc=$RC out='$OUT'" >> "$LOG"
if [ $RC -ne 0 ]; then
    echo "[$(ts)]   NOTE: submission rejected (cluster may be flapping) — will retry next cron tick" >> "$LOG"
fi
