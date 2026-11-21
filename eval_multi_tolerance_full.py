"""One-pass inference, then sweep onset tolerances for COn/COnP/COnPOff.

Reuses the exact inference and metric code paths from training
(validate_full_song + compute_note_f1_single): notes are decoded once at the
recorded thresholds, metrics are recomputed per tolerance on the cached
predictions. mir_eval conventions apply: pitch_tolerance=50 cents and
offset tolerance = 0.5 x onset tolerance (offset_ratio=0.5 default).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from dataset import MIR_ST500_Dataset
from model import CFT_v6
from train_conp_v6_0415 import (
    resolve_config_paths,
    set_seed,
    get_total_frames,
    build_input_chunk,
    frames_to_notes_offset,
    compute_note_f1_single,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--onset", type=float, required=True)
    parser.add_argument("--frame", type=float, required=True)
    parser.add_argument("--offset", type=float, required=True)
    parser.add_argument("--tolerances", type=str,
                        default="0.05,0.075,0.10,0.125,0.15,0.175,0.20")
    parser.add_argument("--save-preds", default=None,
                        help="optional .json path to dump decoded note events")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    tols = [float(t) for t in args.tolerances.split(",")]

    config_path = Path(args.config).resolve()
    with config_path.open() as f:
        config = yaml.safe_load(f)
    config = resolve_config_paths(config, config_path.parent)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_type = config["data"].get("input_type", "cqt")
    hop_length = config["audio"]["hop_length"]
    sample_rate = config["data"]["sample_rate"]
    infer_chunk = config["data"].get("infer_chunk_frames", config["data"]["segment_frames"])

    with open(config["data"]["label_path"]) as f:
        gt_annotations = json.load(f)

    dataset = MIR_ST500_Dataset(config, split=args.split)
    model = CFT_v6(config).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    samples = []  # (song_id, pred_intervals, pred_pitches, ref_intervals, ref_pitches)
    with torch.no_grad():
        for idx in range(len(dataset)):
            inputs, labels, song_id = dataset[idx]
            T_total = get_total_frames(inputs, labels, input_type)

            onset_sig_chunks, frame_sig_chunks, offset_sig_chunks = [], [], []
            for start in range(0, T_total, infer_chunk):
                end = min(start + infer_chunk, T_total)
                input_chunk, chunk_T = build_input_chunk(
                    inputs, input_type, start, end, hop_length, infer_chunk
                )
                input_chunk = input_chunk.to(device)
                onset_pred, frame_pred, offset_pred = model(input_chunk)
                onset_sig_chunks.append(torch.sigmoid(onset_pred[0, :chunk_T]).cpu().numpy())
                frame_sig_chunks.append(torch.sigmoid(frame_pred[0, :chunk_T]).cpu().numpy())
                offset_sig_chunks.append(torch.sigmoid(offset_pred[0, :chunk_T]).cpu().numpy())

            onset_sig = np.concatenate(onset_sig_chunks, axis=0)
            frame_sig = np.concatenate(frame_sig_chunks, axis=0)
            offset_sig = np.concatenate(offset_sig_chunks, axis=0)

            pred_intervals, pred_pitches = frames_to_notes_offset(
                frame_sig, onset_sig, offset_sig,
                hop_length, sample_rate,
                args.onset, args.frame, args.offset,
            )

            raw = gt_annotations.get(song_id)
            if raw is None:
                continue
            ref_notes = [[float(n[0]), float(n[1]), float(n[2])] for n in raw
                         if float(n[1]) - float(n[0]) > 0]
            if not ref_notes:
                continue
            ref_intervals = np.array([[n[0], n[1]] for n in ref_notes])
            ref_pitches = np.array([n[2] for n in ref_notes])

            samples.append((song_id, pred_intervals, pred_pitches,
                            ref_intervals, ref_pitches))
            print(f"[{len(samples)}/{len(dataset)}] song {song_id}: "
                  f"{len(pred_intervals)} pred / {len(ref_intervals)} ref notes", flush=True)

    print(f"\ncheckpoint={args.checkpoint}")
    print(f"checkpoint_epoch={ckpt.get('epoch')}")
    print(f"split={args.split}  songs_evaluated={len(samples)}")
    print(f"decode thresholds onset={args.onset} frame={args.frame} offset={args.offset}")
    print(f"pitch_tolerance=50 cents, offset_tolerance=0.5*onset_tolerance (mir_eval default)\n")

    header = "onset_tol_ms\tCOn_f1\tCOnP_f1\tCOnPOff_f1"
    print(header)
    results = {}
    for tol in tols:
        cons, conps, conpoffs = [], [], []
        for _, pi, pp, ri, rp in samples:
            con, conp, conpoff = compute_note_f1_single(
                pi, pp, ri, rp, onset_tolerance=tol
            )
            if con is not None:
                cons.append(con)
                conps.append(conp)
                conpoffs.append(conpoff)
        row = (float(np.mean(cons)), float(np.mean(conps)), float(np.mean(conpoffs)))
        results[tol] = row
        print(f"{tol * 1000:g}\t{row[0]:.6f}\t{row[1]:.6f}\t{row[2]:.6f}", flush=True)

    if args.save_preds:
        dump = {
            "checkpoint": args.checkpoint,
            "epoch": ckpt.get("epoch"),
            "split": args.split,
            "decode_thresholds": {
                "onset": args.onset, "frame": args.frame, "offset": args.offset,
            },
            "tolerance_sweep": {
                f"{tol:g}": {"COn_f1": r[0], "COnP_f1": r[1], "COnPOff_f1": r[2]}
                for tol, r in results.items()
            },
            "songs": {
                sid: {
                    "pred_intervals": np.asarray(pi).tolist(),
                    "pred_pitches_midi": np.asarray(pp).tolist(),
                }
                for sid, pi, pp, ri, rp in samples
            },
        }
        out = Path(args.save_preds)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(dump, f)
        print(f"\nsaved predictions to {out}")


if __name__ == "__main__":
    main()
