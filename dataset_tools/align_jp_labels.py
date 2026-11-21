"""datajp 标签对齐 + 完整性检查（在计算节点上跑，见 run_jp_labels_align.sbatch）。

背景：datajp 的 `labels.json` 里 onset_sec/offset_sec 是**原曲绝对秒**，但 `seg/` 下的
`_vocals.wav` 是按 `manifest.csv` 的 `[win_start, win_end]` 裁出来的窗口。直接拿标签配
音频会整体偏移 win_start 秒（示例：童话_000 标签 12.66~37.18s，音频只有 24.52s，大半标签
落在音频之外会被静默丢弃）。

本脚本：`onset - win_start`（裁到 0 / 丢掉裁剪后无时长的），输出段级相对秒标签，
再和 dataset.py 的音频解析规则、MIDI 范围一起做一致性审计。
"""
import csv
import json
from pathlib import Path

DS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp")
OUT_DIR = Path("/public_hw/home/cit_ylju/yinlin/mertcftjp/data")
OUT_LABELS = OUT_DIR / "jp_labels_segrel.json"
OUT_AUDIT = OUT_DIR / "jp_labels_audit.json"

MIDI_MIN, MIDI_MAX = 36, 83
SPLITS = ("train", "val", "test")


def resolve_audio(audio_dir: Path, key: str):
    """与 dataset.py::_resolve_audio_path 完全一致的候选顺序。"""
    for name in (
        f"{key}_vocals.flac", f"{key}.flac", f"{key}_vocals.mp3",
        f"{key}_vocals.wav", f"{key}.mp3", f"{key}.wav",
    ):
        p = audio_dir / name
        if p.exists():
            return p
    p = audio_dir / key / "Vocal.wav"
    return p if p.exists() else None


def wav_duration(p: Path):
    import soundfile as sf
    info = sf.info(str(p))
    return info.frames / info.samplerate


def main():
    win_start = {}
    with open(DS / "manifest.csv", newline="") as f:
        for row in csv.DictReader(f):
            win_start[row["key"]] = float(row["win_start"])

    with open(DS / "labels.json") as f:
        labels = json.load(f)

    out, audit = {}, {
        "n_keys_labels": len(labels),
        "n_keys_manifest": len(win_start),
        "keys_missing_win_start": [],
        "notes_in": 0,
        "notes_out": 0,
        "notes_clipped_to_zero": 0,
        "notes_dropped_nonpositive": 0,
        "notes_outside_midi_36_83": 0,
        "keys_max_offset_beyond_audio": [],
        "midi_min_seen": 999,
        "midi_max_seen": -999,
        "split_keys_missing_audio": {},
        "split_keys_missing_labels": {},
        "per_split": {},
    }

    audio_dir = DS / "seg"
    for key, notes in labels.items():
        if key not in win_start:
            audit["keys_missing_win_start"].append(key)
            continue
        s = win_start[key]
        new_notes = []
        for on, off, midi in notes:
            audit["notes_in"] += 1
            m = int(round(midi))
            audit["midi_min_seen"] = min(audit["midi_min_seen"], m)
            audit["midi_max_seen"] = max(audit["midi_max_seen"], m)
            if not (MIDI_MIN <= m <= MIDI_MAX):
                audit["notes_outside_midi_36_83"] += 1
            a, b = float(on) - s, float(off) - s
            if b <= 0:
                audit["notes_dropped_nonpositive"] += 1
                continue
            if a < 0:
                a = 0.0
                audit["notes_clipped_to_zero"] += 1
            new_notes.append([round(a, 6), round(b, 6), float(midi)])
        out[key] = new_notes
        audit["notes_out"] += len(new_notes)

    audio_missing = 0
    for split in SPLITS:
        keys = [l.strip() for l in open(DS / "splits" / f"{split}.txt") if l.strip()]
        miss_audio, miss_labels, dur_short = [], [], []
        n_notes, n_seg_frames = 0, 0
        for key in keys:
            p = resolve_audio(audio_dir, key)
            if p is None:
                miss_audio.append(key)
                continue
            if key not in out:
                miss_labels.append(key)
                continue
            dur = wav_duration(p)
            mx = max((b for _, b, _ in out[key]), default=0.0)
            if mx > dur + 1e-6:
                dur_short.append({"key": key, "max_offset": mx, "wav_dur": round(dur, 3)})
            n_notes += len(out[key])
            n_seg_frames += dur
        audio_missing += len(miss_audio)
        audit["split_keys_missing_audio"][split] = miss_audio[:20]
        audit["split_keys_missing_labels"][split] = miss_labels[:20]
        audit["keys_max_offset_beyond_audio"].extend(dur_short[:20])
        audit["per_split"][split] = {
            "keys": len(keys),
            "notes": n_notes,
            "audio_seconds": round(n_seg_frames, 1),
            "missing_audio": len(miss_audio),
            "missing_labels": len(miss_labels),
            "max_offset_beyond_audio": len(dur_short),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_LABELS, "w") as f:
        json.dump(out, f)
    with open(OUT_AUDIT, "w") as f:
        json.dump(audit, f, indent=1, ensure_ascii=False)

    print(f"wrote {OUT_LABELS}  ({len(out)} keys)")
    print(f"wrote {OUT_AUDIT}")
    for k in ("notes_in", "notes_out", "notes_clipped_to_zero",
              "notes_dropped_nonpositive", "notes_outside_midi_36_83",
              "midi_min_seen", "midi_max_seen"):
        print(f"  {k}: {audit[k]}")
    for split, s in audit["per_split"].items():
        print(f"  [{split}] {s}")


if __name__ == "__main__":
    main()
