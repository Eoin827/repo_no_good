#!/usr/bin/env python3
"""Generate train-only pitch-shift datasets for HookTheory 6924."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import soundfile as sf


DEFAULT_SOURCE_AUDIO = Path(
    "/public_hw/home/cit_ylju/yinlin/cft研究/datasets/17548vocal"
)
DEFAULT_SOURCE_LABELS = Path(
    "/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/"
    "hooktheory_madmom_rmvpe_6924/labels.json"
)
DEFAULT_TRAIN_SPLIT = Path(
    "/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/"
    "hooktheory_madmom_rmvpe_6924/splits/train.txt"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/public_hw/home/cit_ylju/yinlin/cft研究/datasets/hooktheory_6924增强"
)
DEFAULT_RUBBERBAND = Path("/public_hw/home/cit_ylju/.local/bin/rubberband")
SUPPORTED_MAGNITUDES = (1, 2, 3)


@dataclass(frozen=True)
class AudioInfo:
    channels: int
    sample_rate: int
    frames: int
    format: str
    subtype: str


@dataclass(frozen=True)
class AudioJob:
    song_key: str
    semitones: int
    source: Path
    output: Path
    source_info: AudioInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audio", type=Path, default=DEFAULT_SOURCE_AUDIO)
    parser.add_argument("--source-labels", type=Path, default=DEFAULT_SOURCE_LABELS)
    parser.add_argument("--train-split", type=Path, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--rubberband", type=Path, default=DEFAULT_RUBBERBAND)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument(
        "--magnitudes",
        type=int,
        nargs="+",
        default=list(SUPPORTED_MAGNITUDES),
        help="Pitch-shift magnitudes to generate (supported: 1 2 3).",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N training keys (for smoke testing).",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def read_audio_info(path: Path) -> AudioInfo:
    info = sf.info(str(path))
    return AudioInfo(
        channels=info.channels,
        sample_rate=info.samplerate,
        frames=info.frames,
        format=info.format,
        subtype=info.subtype,
    )


def resolve_source_audio(audio_dir: Path, song_key: str) -> Path | None:
    candidates = (
        audio_dir / f"{song_key}_vocals.flac",
        audio_dir / f"{song_key}.flac",
        audio_dir / f"{song_key}_vocals.wav",
        audio_dir / f"{song_key}.wav",
        audio_dir / f"{song_key}_vocals.mp3",
        audio_dir / f"{song_key}.mp3",
    )
    return next((path for path in candidates if path.is_file()), None)


def output_matches(source_info: AudioInfo, output: Path) -> bool:
    if not output.is_file() or output.stat().st_size == 0:
        return False
    try:
        info = read_audio_info(output)
    except (OSError, RuntimeError):
        return False
    return (
        info.format == "WAV"
        and info.channels == source_info.channels
        and info.sample_rate == source_info.sample_rate
        and info.frames == source_info.frames
    )


def normalize_wav_length(source_frames: int, output: Path) -> None:
    """Trim or zero-pad only at the tail to preserve the source timeline."""
    with wave.open(str(output), "rb") as handle:
        params = handle.getparams()
        frames = handle.readframes(handle.getnframes())
    current_frames = len(frames) // (params.nchannels * params.sampwidth)
    if current_frames == source_frames:
        return

    frame_bytes = params.nchannels * params.sampwidth
    if current_frames > source_frames:
        frames = frames[: source_frames * frame_bytes]
    else:
        frames += b"\x00" * ((source_frames - current_frames) * frame_bytes)

    normalized = output.with_name(
        f".{output.stem}.normalized.{os.getpid()}.{threading.get_ident()}.wav"
    )
    try:
        with wave.open(str(normalized), "wb") as handle:
            handle.setparams(params)
            handle.writeframes(frames)
        os.replace(normalized, output)
    finally:
        normalized.unlink(missing_ok=True)


def shifted_annotations(
    annotations: Dict[str, List[List[float]]],
    song_keys: Sequence[str],
    semitones: int,
) -> Dict[str, List[List[float]]]:
    return {
        song_key: [
            [float(onset), float(offset), float(midi) + semitones]
            for onset, offset, midi in annotations[song_key]
        ]
        for song_key in song_keys
    }


def category_dir(output_root: Path, semitones: int) -> Path:
    direction = "plus" if semitones > 0 else "minus"
    return output_root / f"pitch_shift_{abs(semitones)}" / direction


def validate_inputs(
    args: argparse.Namespace,
    annotations: Dict[str, List[List[float]]],
    song_keys: Sequence[str],
) -> Tuple[Dict[str, Path], Dict[str, AudioInfo]]:
    if not args.rubberband.is_file() or not os.access(args.rubberband, os.X_OK):
        raise FileNotFoundError(f"Rubber Band executable is unavailable: {args.rubberband}")
    if len(song_keys) != len(set(song_keys)):
        raise RuntimeError("Training split contains duplicate song keys")

    missing_labels = [song_key for song_key in song_keys if song_key not in annotations]
    if missing_labels:
        raise RuntimeError(f"Missing labels for training keys: {missing_labels[:20]}")

    source_paths: Dict[str, Path] = {}
    missing_audio = []
    for song_key in song_keys:
        path = resolve_source_audio(args.source_audio, song_key)
        if path is None:
            missing_audio.append(song_key)
        else:
            source_paths[song_key] = path
    if missing_audio:
        raise RuntimeError(f"Missing audio for training keys: {missing_audio[:20]}")

    source_infos = {
        song_key: read_audio_info(path) for song_key, path in source_paths.items()
    }
    invalid_audio = [
        (song_key, asdict(info))
        for song_key, info in source_infos.items()
        if info.channels < 1 or info.sample_rate < 1 or info.frames < 1
    ]
    if invalid_audio:
        raise RuntimeError(f"Invalid source audio metadata: {invalid_audio[:20]}")
    return source_paths, source_infos


def prepare_metadata(
    args: argparse.Namespace,
    annotations: Dict[str, List[List[float]]],
    song_keys: Sequence[str],
    semitone_values: Sequence[int],
    source_paths: Dict[str, Path],
    source_infos: Dict[str, AudioInfo],
) -> List[AudioJob]:
    jobs: List[AudioJob] = []
    categories = []
    format_counts = Counter(
        (info.sample_rate, info.channels, info.format, info.subtype)
        for info in source_infos.values()
    )
    source_formats = [
        {
            "sample_rate": values[0],
            "channels": values[1],
            "format": values[2],
            "subtype": values[3],
            "song_count": count,
        }
        for values, count in sorted(format_counts.items())
    ]

    for semitones in semitone_values:
        out_dir = category_dir(args.output_root, semitones)
        audio_dir = out_dir / "audio"
        splits_dir = out_dir / "splits"
        audio_dir.mkdir(parents=True, exist_ok=True)
        splits_dir.mkdir(parents=True, exist_ok=True)

        labels = shifted_annotations(annotations, song_keys, semitones)
        atomic_dump_json(out_dir / "labels.json", labels)
        atomic_write_text(
            splits_dir / "train.txt", "".join(f"{song_key}\n" for song_key in song_keys)
        )
        atomic_write_text(splits_dir / "val.txt", "")
        atomic_write_text(splits_dir / "test.txt", "")

        midi_values = [note[2] for notes in labels.values() for note in notes]
        manifest = {
            "dataset_name": f"hooktheory_6924_train_pitch_{semitones:+d}",
            "created_utc": utc_now(),
            "source_audio_dir": str(args.source_audio.resolve()),
            "source_label_path": str(args.source_labels.resolve()),
            "source_train_split": str(args.train_split.resolve()),
            "train_song_count": len(song_keys),
            "pitch_shift_semitones": semitones,
            "label_rule": "onset and offset unchanged; MIDI pitch += pitch_shift_semitones",
            "duration_policy": (
                "output is trimmed or zero-padded at the tail to exactly match "
                "the source sample count"
            ),
            "shifted_label_midi_min": min(midi_values),
            "shifted_label_midi_max": max(midi_values),
            "source_audio_formats": source_formats,
            "output_container": "WAV; sample rate and channel count match each source",
            "algorithm": {
                "library": "Rubber Band 3.3.0",
                "executable": str(args.rubberband.resolve()),
                "engine": "R2",
                "mode": "realtime high-quality pitch",
                "options": [
                    "--fast",
                    "--realtime",
                    "--pitch-hq",
                    "--formant",
                    "--crisp 5",
                    "--no-threads",
                ],
            },
        }
        atomic_dump_json(out_dir / "augmentation_manifest.json", manifest)

        categories.append(
            {
                "semitones": semitones,
                "root": str(out_dir.resolve()),
                "audio_dir": str(audio_dir.resolve()),
                "label_path": str((out_dir / "labels.json").resolve()),
                "splits_dir": str(splits_dir.resolve()),
                "expected_audio_files": len(song_keys),
            }
        )
        jobs.extend(
            AudioJob(
                song_key=song_key,
                semitones=semitones,
                source=source_paths[song_key],
                output=audio_dir / f"{song_key}_vocals.wav",
                source_info=source_infos[song_key],
            )
            for song_key in song_keys
        )

    atomic_dump_json(
        args.output_root / "augmentation_index.json",
        {
            "description": "HookTheory 6924 train-only vocal pitch augmentation",
            "source_train_song_count": len(song_keys),
            "validation_and_test_augmented": False,
            "categories": categories,
        },
    )
    readme = """# HookTheory 6924 Train Pitch Augmentation

Only keys from the original 5,540-song training split are augmented. Validation
and test songs are intentionally excluded. Each category is independently
readable and contains WAV audio, synchronized `labels.json`, train-only split
files, and an `augmentation_manifest.json` provenance record.

Audio is pitch shifted with Rubber Band while duration is preserved. Label
onset and offset times are unchanged; MIDI pitch is shifted by the category
amount. The generator is idempotent and skips complete, format-matched outputs.
"""
    atomic_write_text(args.output_root / "README.md", readme)
    return jobs


def render_job(job: AudioJob, rubberband: Path, force: bool) -> Tuple[str, AudioJob, float]:
    if not force and output_matches(job.source_info, job.output):
        return "skip", job, 0.0

    temp = job.output.with_name(
        f".{job.output.stem}.tmp.{os.getpid()}.{threading.get_ident()}.wav"
    )
    temp.unlink(missing_ok=True)
    command = [
        str(rubberband),
        "-q",
        "-2",
        "-R",
        "--pitch-hq",
        "-F",
        "-c",
        "5",
        "--no-threads",
        "-p",
        str(job.semitones),
        str(job.source),
        str(temp),
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Rubber Band failed for {job.song_key} {job.semitones:+d}: "
                f"{completed.stderr.strip()}"
            )
        normalize_wav_length(job.source_info.frames, temp)
        if not output_matches(job.source_info, temp):
            raise RuntimeError(
                f"Output mismatch for {job.song_key} {job.semitones:+d}: "
                f"source={asdict(job.source_info)} output={asdict(read_audio_info(temp))}"
            )
        os.replace(temp, job.output)
    finally:
        temp.unlink(missing_ok=True)
    return "ok", job, time.monotonic() - started


def write_progress(
    output_root: Path,
    total: int,
    completed: int,
    counts: Dict[str, int],
    failure_count: int,
    started: float,
) -> None:
    atomic_dump_json(
        output_root / "generation_progress.json",
        {
            "updated_utc": utc_now(),
            "requested_jobs": total,
            "completed_jobs": completed,
            "generated": counts["ok"],
            "skipped_existing": counts["skip"],
            "failure_count": failure_count,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    )


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    magnitudes = tuple(dict.fromkeys(args.magnitudes))
    unsupported = [value for value in magnitudes if value not in SUPPORTED_MAGNITUDES]
    if unsupported:
        raise ValueError(f"Unsupported pitch-shift magnitudes: {unsupported}")

    song_keys = [
        line.strip()
        for line in args.train_split.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        song_keys = song_keys[: args.limit]
    if not song_keys:
        raise RuntimeError("Training split is empty")

    with open(args.source_labels, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_paths, source_infos = validate_inputs(args, annotations, song_keys)
    semitone_values = tuple(
        semitones for magnitude in magnitudes for semitones in (magnitude, -magnitude)
    )
    jobs = prepare_metadata(
        args,
        annotations,
        song_keys,
        semitone_values,
        source_paths,
        source_infos,
    )

    estimated_bytes = sum(
        info.frames * info.channels * 3 for info in source_infos.values()
    ) * len(semitone_values)
    print(
        f"Starting {len(jobs)} audio jobs with {args.workers} workers for "
        f"{len(song_keys)} train songs, semitones={semitone_values}, "
        f"estimated_PCM24_GiB={estimated_bytes / 1024**3:.2f}",
        flush=True,
    )

    counts = {"ok": 0, "skip": 0}
    failures = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(render_job, job, args.rubberband, args.force) for job in jobs
        ]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            try:
                status, job, elapsed = future.result()
                counts[status] += 1
                if completed_count % 100 == 0 or completed_count == len(jobs):
                    print(
                        f"[{completed_count}/{len(jobs)}] ok={counts['ok']} "
                        f"skip={counts['skip']} failures={len(failures)} "
                        f"last={job.song_key}:{job.semitones:+d} ({elapsed:.2f}s)",
                        flush=True,
                    )
                    write_progress(
                        args.output_root,
                        len(jobs),
                        completed_count,
                        counts,
                        len(failures),
                        started,
                    )
            except Exception as exc:
                failures.append(str(exc))
                print(f"ERROR: {exc}", flush=True)

    summary = {
        "finished_utc": utc_now(),
        "requested_jobs": len(jobs),
        "generated": counts["ok"],
        "skipped_existing": counts["skip"],
        "failures": failures,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "workers": args.workers,
    }
    atomic_dump_json(args.output_root / "generation_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
