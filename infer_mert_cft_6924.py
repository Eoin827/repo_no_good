#!/usr/bin/env python3
"""Infer MERT-CFT model on the 6924 test split and dump per-song note predictions.

Output format: {song_id: [[onset_sec, offset_sec, midi], ...]}
(This matches labels.json / evaluate_github.py input.)

Usage:
  python3 -u infer_mert_cft_6924.py \
      --config config_hooktheory_6924_1src.yaml \
      --checkpoint outputs/run_mert_hooktheory_6924_1src/20260725_201730_COnP/checkpoints/conp1_0.745243_epoch0006.pt \
      --split test --onset 0.75 --frame 0.40 --offset 0.10 \
      --output mert_cft_pred_test.json
"""
import argparse
import json
import logging
import pathlib
import sys

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# MERT-CFT modules (train_conp_v6_0415.py defines the reusable helpers)
from train_conp_v6_0415 import (
    build_input_chunk, frames_to_notes_offset, resolve_config_paths,
)
from dataset import MIR_ST500_Dataset


def get_total_frames(inputs, labels, input_type):
    """Frames of the full-song input.
    Matches train_conp_v6_0415.get_total_frames: for waveform input the frame
    count comes from the frame label (sample_count / hop_length)."""
    if input_type == "cqt":
        return inputs.shape[1]
    return labels["frame"].shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--onset", type=float, default=0.75)
    ap.add_argument("--frame", type=float, default=0.40)
    ap.add_argument("--offset", type=float, default=0.10)
    ap.add_argument("--output", default="mert_cft_pred_test.json")
    ap.add_argument("--infer_chunk", type=int, default=512)
    ap.add_argument("--max_songs", type=int, default=None)
    ap.add_argument(
        "--raw_output_dir",
        default=None,
        help="Optional directory for per-song NPZ files containing raw sigmoid curves.",
    )
    ap.add_argument(
        "--metadata_output",
        default=None,
        help="Optional manifest JSON; defaults to <raw_output_dir>/manifest.json.",
    )
    args = ap.parse_args()

    import yaml
    config = yaml.safe_load(open(args.config))
    config = resolve_config_paths(config, str(pathlib.Path(args.config).parent))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"device={device}")

    # Model
    from model import CFT_v6 as CFT
    model = CFT(config).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    logging.info(f"loaded checkpoint {args.checkpoint}")

    hop_length = config["audio"]["hop_length"]
    sample_rate = config["data"]["sample_rate"]
    input_type = config["data"]["input_type"]
    infer_chunk = args.infer_chunk

    raw_output_dir = None
    if args.raw_output_dir:
        raw_output_dir = pathlib.Path(args.raw_output_dir)
        raw_output_dir.mkdir(parents=True, exist_ok=True)
    raw_manifest = {
        "format": "mert_cft_raw_probabilities_v1",
        "config": str(pathlib.Path(args.config).resolve()),
        "checkpoint": str(pathlib.Path(args.checkpoint).resolve()),
        "split": args.split,
        "infer_chunk": infer_chunk,
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "frame_time": hop_length / sample_rate,
        "num_pitches": 48,
        "midi_min": 36,
        "songs": {},
    }

    # Dataset (test split; full songs)
    ds = MIR_ST500_Dataset(config, split=args.split)
    total = len(ds) if args.max_songs is None else min(args.max_songs, len(ds))
    logging.info(f"dataset split={args.split} len={len(ds)} infer {total}")

    preds = {}
    with torch.no_grad():
        for idx in range(total):
            inputs, labels, song_id = ds[idx]
            T_total = get_total_frames(inputs, labels, input_type)

            onset_chunks, frame_chunks, offset_chunks = [], [], []
            for start in range(0, T_total, infer_chunk):
                end = min(start + infer_chunk, T_total)
                input_chunk, chunk_T = build_input_chunk(
                    inputs, input_type, start, end, hop_length, infer_chunk
                )
                input_chunk = input_chunk.to(device)
                onset_pred, frame_pred, offset_pred = model(input_chunk)
                onset_chunks.append(torch.sigmoid(onset_pred[0, :chunk_T]).cpu().numpy())
                frame_chunks.append(torch.sigmoid(frame_pred[0, :chunk_T]).cpu().numpy())
                offset_chunks.append(torch.sigmoid(offset_pred[0, :chunk_T]).cpu().numpy())

            onset_sig = np.concatenate(onset_chunks, axis=0)
            frame_sig = np.concatenate(frame_chunks, axis=0)
            offset_sig = np.concatenate(offset_chunks, axis=0)

            intervals, pitches = frames_to_notes_offset(
                frame_sig, onset_sig, offset_sig,
                hop_length, sample_rate,
                args.onset, args.frame, args.offset,
            )
            notes = [[float(a), float(b), float(p)] for (a, b), p in zip(intervals, pitches)]
            preds[song_id] = notes
            if raw_output_dir is not None:
                raw_name = f"{idx:03d}.npz"
                np.savez(
                    raw_output_dir / raw_name,
                    onset_prob=onset_sig.astype(np.float32, copy=False),
                    frame_prob=frame_sig.astype(np.float32, copy=False),
                    offset_prob=offset_sig.astype(np.float32, copy=False),
                )
                raw_manifest["songs"][song_id] = {
                    "index": idx,
                    "file": raw_name,
                    "num_frames": int(T_total),
                    "num_notes": len(notes),
                }
            if (idx + 1) % 50 == 0 or idx == total - 1:
                logging.info(f"[{idx+1}/{total}] {song_id}: {len(notes)} notes")

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(preds, f, ensure_ascii=False, indent=1)
    n_with_notes = sum(1 for v in preds.values() if len(v) > 0)
    logging.info(f"wrote {len(preds)} predictions to {output_path} "
                 f"({n_with_notes} with notes)")

    if raw_output_dir is not None:
        metadata_path = (
            pathlib.Path(args.metadata_output)
            if args.metadata_output
            else raw_output_dir / "manifest.json"
        )
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w") as f:
            json.dump(raw_manifest, f, ensure_ascii=False, indent=2)
        logging.info(
            f"wrote raw probability curves for {len(raw_manifest['songs'])} songs "
            f"to {raw_output_dir}"
        )
        logging.info(f"wrote raw probability manifest to {metadata_path}")


if __name__ == "__main__":
    main()
