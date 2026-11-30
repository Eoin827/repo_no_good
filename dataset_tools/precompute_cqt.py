#!/usr/bin/env python3
"""Precompute 288-bin CQT arrays for the CQT-CFT frontend.

Provenance: the CQT computation below is copied unchanged from
precompute_cqt_paper.py in CFHTransformer_0415 (last present at commit 88030e2,
deleted in 1e24ad5). That script built cft研究/datasets/cqt_cache_50ms/ with
sr=16000, hop=800 (50 ms). Only the plumbing changed: paths, sample rate and hop
are arguments, song ids come from split files, audio is resolved the same way as
dataset.py, and the visualisation PNGs were dropped (they did not affect the
arrays).

Recipe (per song):
    y = librosa.load(path, sr=SR, mono=True)
    C = librosa.cqt(y, sr=SR, hop_length=HOP, fmin=G1, n_bins=288, bins_per_octave=48)
    X = librosa.amplitude_to_db(|C|, ref=np.max)      # per-song peak = 0 dB, floor -80 dB
    save float32 (288, T) to <out_dir>/<song_id>.npy

The frame step is HOP / SR. librosa needs HOP to be a multiple of 2**(n_octaves-1)
= 32 for 6 octaves, so:
    50 ms (paper / original cache):  --sr 16000 --hop 800
    25 ms (matched to MERT grid):    --sr 32000 --hop 800
(24 kHz / hop 600 is NOT valid for librosa's CQT.)

Examples:
    # original 50 ms recipe on MERT's audio
    python dataset_tools/precompute_cqt.py --audio-dir .../vocal_wav \
        --splits splits_v11good/train.txt splits_v11good/val.txt splits_v11good/test.txt \
        --out-dir .../cqt_16k_hop800/npy --sr 16000 --hop 800

    # check that recipe against the legacy cache on a few songs (no files written)
    python dataset_tools/precompute_cqt.py --audio-dir .../vocal_wav --ids 1 2 3 \
        --sr 16000 --hop 800 --compare-to .../cqt_cache_50ms/npy
"""
from __future__ import annotations

import os

# One math thread per process: with N worker processes each spawning a thread per
# core, the job oversubscribes its CPUs and looks hung. Must be set before numpy.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import librosa
import numpy as np

CQT_BINS = 288
BINS_PER_OCTAVE = 48
FMIN = librosa.note_to_hz("G1")  # 48.9994 Hz, matches audio.fmin in the configs

# Same lookup order as dataset.py::_resolve_audio_path.
AUDIO_CANDIDATES = (
    "{sid}_vocals.flac", "{sid}.flac", "{sid}_vocals.mp3", "{sid}_vocals.wav",
    "{sid}.mp3", "{sid}.wav", "{sid}/Vocal.wav",
)


def resolve_audio(audio_dir: Path, sid: str) -> Path | None:
    for pattern in AUDIO_CANDIDATES:
        path = audio_dir / pattern.format(sid=sid)
        if path.exists():
            return path
    return None


def compute_cqt_db(path: Path, sr: int, hop: int) -> np.ndarray:
    audio, _ = librosa.load(str(path), sr=sr, mono=True)
    cqt_complex = librosa.cqt(
        audio,
        sr=sr,
        hop_length=hop,
        fmin=FMIN,
        n_bins=CQT_BINS,
        bins_per_octave=BINS_PER_OCTAVE,
    )
    return librosa.amplitude_to_db(np.abs(cqt_complex), ref=np.max).astype(np.float32)


def process_one(task):
    sid, args = task
    t0 = time.time()
    print(f"[start] {sid} (pid {os.getpid()})", flush=True)
    sid, status, msg = _process_one(sid, args)
    elapsed = f"{time.time() - t0:.1f}s"
    return sid, status, f"{msg} ({elapsed})" if msg else elapsed


def _process_one(sid, args):
    path = resolve_audio(args.audio_dir, sid)
    if path is None:
        return sid, "error", f"no audio for {sid} in {args.audio_dir}"
    try:
        if args.compare_to is not None:
            ref_path = args.compare_to / f"{sid}.npy"
            if not ref_path.exists():
                return sid, "error", f"no reference {ref_path}"
            new = compute_cqt_db(path, args.sr, args.hop)
            ref = np.load(str(ref_path))
            t = min(new.shape[1], ref.shape[1])
            diff = np.abs(new[:, :t] - ref[:, :t])
            return sid, "compare", (
                f"new {new.shape} ref {ref.shape} | max|diff| {diff.max():.4f} dB "
                f"mean|diff| {diff.mean():.4f} dB | interior max (skip 5 frames each end) "
                f"{diff[:, 5:t - 5].max() if t > 10 else float('nan'):.4f} dB"
            )
        out_path = args.out_dir / f"{sid}.npy"
        if out_path.exists() and not args.overwrite:
            return sid, "skip", None
        np.save(str(out_path), compute_cqt_db(path, args.sr, args.hop))
        return sid, "ok", None
    except Exception as e:  # report and continue with the other songs
        return sid, "error", repr(e)


def read_ids(args) -> list[str]:
    ids = list(args.ids or [])
    for split_file in args.splits or []:
        ids += [line.strip() for line in Path(split_file).read_text().splitlines() if line.strip()]
    return list(dict.fromkeys(ids))  # de-duplicate, keep order


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--splits", nargs="+", help="split files listing song ids (one per line)")
    p.add_argument("--ids", nargs="+", help="explicit song ids")
    p.add_argument("--out-dir", type=Path, help="where to write <sid>.npy")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--hop", type=int, default=800)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)),
                   help="parallel processes (default: SLURM_CPUS_PER_TASK or 4); 1 = no subprocesses")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--compare-to", type=Path, help="existing cache dir to diff against; writes nothing")
    args = p.parse_args()

    n_octaves = int(np.ceil(CQT_BINS / BINS_PER_OCTAVE))
    if args.hop % 2 ** (n_octaves - 1):
        p.error(f"--hop {args.hop} must be a multiple of {2 ** (n_octaves - 1)} for a "
                f"{n_octaves}-octave librosa CQT (e.g. 16000/800 = 50 ms, 32000/800 = 25 ms)")
    ids = read_ids(args)
    if not ids:
        p.error("give --splits and/or --ids")
    if args.compare_to is None:
        if args.out_dir is None:
            p.error("--out-dir is required unless --compare-to is given")
        args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{len(ids)} songs | sr={args.sr} hop={args.hop} ({1000 * args.hop / args.sr:g} ms) "
          f"| fmin={FMIN:.4f} Hz | librosa {librosa.__version__}", flush=True)
    counts = {"ok": 0, "skip": 0, "error": 0, "compare": 0}
    tasks = [(sid, args) for sid in ids]

    def report(result):
        sid, status, msg = result
        counts[status] += 1
        print(f"[{status}] {sid}: {msg}", flush=True)

    if args.workers <= 1:
        for task in tasks:  # no subprocesses: simplest to debug
            report(process_one(task))
    else:
        # 'spawn', not fork: forking after numpy/numba/soxr have started threads
        # can deadlock the children.
        with mp.get_context("spawn").Pool(processes=args.workers) as pool:
            for result in pool.imap_unordered(process_one, tasks):
                report(result)
    print("done:", counts)
    if counts["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
