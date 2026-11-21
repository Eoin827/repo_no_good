"""量一下 datajp 标签的序列性质，给"CTC + 时值"这条路线做可行性判断。

问题清单：
  1. 是否严格单声部？（CTC 只能吐单标签序列，复调就废了）
  2. 同音相邻（同 pitch 连续）有多少是零间隙？这些在 CTC 下会被 blank 合并成一个音
  3. 时值分布 / 段内音符数 / 段内静音间隙（决定"时值能不能后处理出来"）
  4. 拍表可用性（_data.json 的 beats 非空比例）—— 后处理量化时值的依据
"""
import json
import statistics as st
from pathlib import Path

JP = Path("/public_hw/home/cit_ylju/yinlin/mertcftjp")
LABELS = JP / "data/jp_labels_segrel.json"
SPLITS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits")
SEG = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg")
SPLIT_NAMES = ("train", "val", "test")

OVERLAP_EPS = 0.03   # 重叠超过 30ms 才算复调
GAP_TOL = 0.05       # 同音间隙 <= 50ms 视为"连着"


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main():
    labels = json.load(open(LABELS))
    out = {}

    for split in SPLIT_NAMES:
        keys = [l.strip() for l in open(SPLITS / f"{split}.txt") if l.strip()]
        n_seg = n_notes = 0
        poly_segs = set()
        poly_pairs = 0
        max_poly = 0
        dur_all = []
        notes_per_seg = []
        gaps_all = []
        segs_with_long_gap = 0
        same_pitch_pairs = 0
        same_pitch_touching = 0
        same_pitch_short_gap = 0
        first_note_at_boundary = 0
        last_note_at_end = 0
        beats_available = beats_checked = 0
        seg_with_beat_grid_ok = 0

        for k in keys:
            notes = labels.get(k)
            if not notes:
                continue
            n_seg += 1
            notes = sorted(notes, key=lambda x: (x[0], x[1]))
            n_notes += len(notes)
            notes_per_seg.append(len(notes))
            seg_dur = 0.0

            # 1) 复调
            active = []
            cur_poly = 0
            for o, off, p in notes:
                active = [t for t in active if t > o + OVERLAP_EPS]
                cur_poly = len(active) + 1
                if cur_poly > max_poly:
                    max_poly = cur_poly
                if cur_poly > 1:
                    poly_pairs += 1
                    poly_segs.add(k)
                active.append(off)
                dur_all.append(off - o)

            # 2) 同音相邻
            for a, b in zip(notes, notes[1:]):
                same = int(round(a[2])) == int(round(b[2]))
                gap = b[0] - a[1]
                if gap > 0:
                    gaps_all.append(gap)
                if same:
                    same_pitch_pairs += 1
                    if gap <= 0:
                        same_pitch_touching += 1
                    elif gap <= GAP_TOL:
                        same_pitch_short_gap += 1
            if any(g > 1.0 for g in
                   [b[0] - a[1] for a, b in zip(notes, notes[1:])]):
                segs_with_long_gap += 1
            if notes[0][0] <= 0.05:
                first_note_at_boundary += 1

            # 3) 拍表可用性（抽样，避免 IO 太重）
            if beats_checked < 400:
                beats_checked += 1
                dj = SEG / k.split("/")[0] / f"{k.split('/')[1]}_data.json"
                try:
                    d = json.load(open(dj))
                    if d.get("beats"):
                        beats_available += 1
                        if d.get("grid"):
                            seg_with_beat_grid_ok += 1
                except Exception:
                    pass

        out[split] = {
            "segments": n_seg,
            "notes": n_notes,
            "notes_per_seg_mean": round(n_notes / max(1, n_seg), 2),
            "notes_per_seg_median": st.median(notes_per_seg) if notes_per_seg else None,
            "polyphonic_segments": len(poly_segs),
            "polyphonic_pairs": poly_pairs,
            "max_polyphony": max_poly,
            "dur_mean_s": round(st.mean(dur_all), 3) if dur_all else None,
            "dur_median_s": round(st.median(dur_all), 3) if dur_all else None,
            "dur_p05_s": round(pct(dur_all, 0.05), 3) if dur_all else None,
            "dur_p95_s": round(pct(dur_all, 0.95), 3) if dur_all else None,
            "same_pitch_pairs": same_pitch_pairs,
            "same_pitch_touching(gap<=0)": same_pitch_touching,
            "same_pitch_gap_0_50ms": same_pitch_short_gap,
            "inter_note_gaps": len(gaps_all),
            "gap_median_s": round(st.median(gaps_all), 3) if gaps_all else None,
            "gap_p95_s": round(pct(gaps_all, 0.95), 3) if gaps_all else None,
            "segments_with_gap_gt_1s": segs_with_long_gap,
            "segments_starting_on_boundary": first_note_at_boundary,
            "beats_checked": beats_checked,
            "beats_available": beats_available,
            "beats_with_grid": seg_with_beat_grid_ok,
        }

    outp = JP / "data/jp_label_sequence_stats.json"
    with open(outp, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for split, s in out.items():
        print(f"\n===== {split} =====")
        for k, v in s.items():
            print(f"  {k}: {v}")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
