#!/usr/bin/env python3
"""Standalone final held-out test evaluation for a clean-protocol run.

Replicates the post-loop block of train_conp_v6_0415.py exactly:
  1. Load the val-selected best checkpoint (conp1.pt).
  2. Run find_best_threshold on the VAL set (val-only tuning — test not involved).
  3. Run validate_full_song on the TEST set ONCE with the tuned thresholds.
  4. Log [FINAL TEST HELD-OUT] and append a final_heldout row to test_monitor.txt.

Use this when a run's best checkpoint is already on disk but the training loop
hasn't reached natural completion (e.g. you stopped an overfitting run early).
The reported number this produces is identical to what the trainer would emit
at end-of-run.

Usage:
  python final_eval_heldout.py --config <config.yaml> --checkpoint <conp1.pt>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import yaml

# Reuse the trainer's building blocks — same module, same call signatures.
from train_conp_v6_0415 import (
    CFT_v2,
    CFTLoss,
    MIR_ST500_Dataset,
    validate_full_song,
    find_best_threshold,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="path to the val-selected conp1_*.pt checkpoint")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    # --- logger ---
    logger = logging.getLogger("final_eval")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)

    # --- device ---
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device: {device}")

    # --- config-derived values (mirror the trainer's setup) ---
    hop_length = config["audio"]["hop_length"]
    sample_rate = config["data"]["sample_rate"]
    input_type = config["data"].get("input_type", "cqt")
    infer_chunk = config["data"].get("infer_chunk_frames", 512)
    threshold_workers = config["training"].get("threshold_workers", 12)
    threshold_top_k = config["training"].get("threshold_top_k_onset_frame", 2)

    # --- GT annotations (for ref notes in eval) ---
    gt_json_path = config["data"]["label_path"]
    with open(gt_json_path) as f:
        gt_annotations = json.load(f)
    logger.info(f"Loaded GT annotations from {gt_json_path}")

    # --- datasets: val (for threshold tuning) + test (held-out, evaluated once) ---
    val_dataset = MIR_ST500_Dataset(config, split="val")
    test_dataset = MIR_ST500_Dataset(config, split="test")
    logger.info(f"Val songs: {len(val_dataset)} | Test songs: {len(test_dataset)}")

    # --- model + load checkpoint ---
    model = CFT_v2(config).to(device)
    logger.info(f"Loading val-selected checkpoint: {args.checkpoint.name}")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    src_epoch = payload.get("epoch", -1)
    logger.info(f"Checkpoint epoch={src_epoch}")

    # --- criterion (same as trainer) ---
    criterion = CFTLoss(
        onset_weight=config["loss"]["onset_weight"],
        offset_weight=config["loss"]["offset_weight"],
        frame_weight=config["loss"]["frame_weight"],
        onset_pos_weight=config["loss"]["onset_pos_weight"],
    )

    # --- step 1: end-of-run threshold search on VAL (val-only, test not involved) ---
    logger.info("[FINAL TEST] Running end-of-run threshold search on val set...")
    ft_on, ft_fr, ft_of = find_best_threshold(
        model, val_dataset, criterion, device, hop_length, sample_rate,
        logger, gt_annotations=gt_annotations,
        input_type=input_type, infer_chunk=infer_chunk,
        threshold_workers=threshold_workers,
        top_k_onset_frame=threshold_top_k,
    )
    logger.info(
        f"[FINAL TEST] thresholds on={ft_on:.2f} frame={ft_fr:.2f} offset={ft_of:.2f} "
        f"(tuned on val, end-of-run search)"
    )

    # --- step 2: single held-out TEST eval with tuned thresholds ---
    logger.info("[FINAL TEST] Evaluating on held-out test set (the ONLY test eval)...")
    fin_loss, fin_con, fin_conp, fin_conpoff, _, _ = validate_full_song(
        model, test_dataset, criterion, device, hop_length, sample_rate,
        onset_thresh=ft_on, frame_thresh=ft_fr, offset_thresh=ft_of,
        gt_annotations=gt_annotations, input_type=input_type, infer_chunk=infer_chunk,
    )

    # --- report (same format as the trainer's post-loop block) ---
    record = {
        "epoch": src_epoch,
        "trigger": "final_heldout",
        "COn_f1": fin_con,
        "COnP_f1": fin_conp,
        "COnPOff_f1": fin_conpoff,
        "onset_thresh": ft_on,
        "frame_thresh": ft_fr,
        "offset_thresh": ft_of,
    }
    print()
    print("=" * 60)
    print(f"[FINAL TEST HELD-OUT] epoch={src_epoch}")
    print(f"  COn_f1    = {fin_con:.6f}")
    print(f"  COnP_f1   = {fin_conp:.6f}")
    print(f"  COnPOff_f1= {fin_conpoff:.6f}")
    print(f"  thresholds: on={ft_on:.2f} fr={ft_fr:.2f} off={ft_of:.2f} (tuned on val)")
    print("=" * 60)

    # also append to the run's test_monitor.txt if we can find it
    run_dir = Path(config["training"]["run_dir"]).resolve()
    # the newest *_COnP subdir under run_dir
    subdirs = sorted(run_dir.glob("*_COnP"), key=lambda p: p.stat().st_mtime, reverse=True)
    if subdirs:
        tm = subdirs[0] / "test_monitor.txt"
        with open(tm, "a") as tf:
            tf.write(
                f"{src_epoch}\tfinal_heldout\t{fin_loss:.6f}\t"
                f"{fin_con:.6f}\t{fin_conp:.6f}\t{fin_conpoff:.6f}\t"
                f"{ft_on:.2f}\t{ft_fr:.2f}\t{ft_of:.2f}\n"
            )
        logger.info(f"Appended final_heldout row to {tm}")


if __name__ == "__main__":
    main()
