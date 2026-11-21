"""列出 datajp 里"≥3 个连续 同音高+同时值+零间隙"的音符串，供人工查看谱面/音频。

输出每个实例的：key（=sid_歌名/段名）、midi、duration_beat、连续个数、
各自的 onset_beat / onset_sec，以及 .json / .mid / _vocals.wav 的绝对路径。
"""
import json
from collections import Counter
from pathlib import Path

SEG = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg")
SPLITS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits")
GAP_TOL = 0.05
MIN_RUN = 3
MAX_LIST = 30


def main():
    runs = []
    pair_same_same = 0
    pair_same_all = 0
    seg_with_run = set()
    songs_with_run = set()
    per_split = Counter()

    for split in ("train", "val", "test"):
        keys = [l.strip() for l in open(SPLITS / f"{split}.txt") if l.strip()]
        for k in keys:
            d, base = k.split("/")
            jf = SEG / d / f"{base}.json"
            if not jf.exists():
                continue
            notes = sorted(json.load(open(jf))["notes"], key=lambda x: float(x["onset_sec"]))

            # 先统计"同音相邻"里的同时值比例
            for a, b in zip(notes, notes[1:]):
                if int(a["midi"]) != int(b["midi"]):
                    continue
                if float(b["onset_sec"]) - float(a["offset_sec"]) > GAP_TOL:
                    continue
                pair_same_all += 1
                if abs(float(a["duration_beat"]) - float(b["duration_beat"])) < 1e-6:
                    pair_same_same += 1

            # 找 maximal run
            i = 0
            while i < len(notes):
                j = i
                while j + 1 < len(notes):
                    a, b = notes[j], notes[j + 1]
                    if (int(a["midi"]) == int(b["midi"])
                            and abs(float(a["duration_beat"]) - float(b["duration_beat"])) < 1e-6
                            and float(b["onset_sec"]) - float(a["offset_sec"]) <= GAP_TOL):
                        j += 1
                    else:
                        break
                if j - i + 1 >= MIN_RUN:
                    run = notes[i:j + 1]
                    runs.append({
                        "split": split, "key": k, "midi": int(run[0]["midi"]),
                        "duration_beat": float(run[0]["duration_beat"]), "n": len(run),
                        "onset_beat": [float(x["onset_beat"]) for x in run],
                        "onset_sec": [round(float(x["onset_sec"]), 3) for x in run],
                        "offset_sec_last": round(float(run[-1]["offset_sec"]), 3),
                    })
                    seg_with_run.add(k)
                    songs_with_run.add(k.split("/")[0])
                    per_split[split] += 1
                i = j + 1

    print(f"同音相邻(零间隙)对: {pair_same_all}   其中同时值: {pair_same_same} "
          f"({100.0*pair_same_same/max(1,pair_same_all):.1f}%)")
    print(f"≥{MIN_RUN} 连串实例: {len(runs)} 个，分布在 {len(seg_with_run)} 段 / "
          f"{len(songs_with_run)} 首歌   按 split: {dict(per_split)}")
    print(f"\n最长的串长度: {max((r['n'] for r in runs), default=0)}")

    # 落盘：全部实例 + 按歌汇总
    out = Path("/public_hw/home/cit_ylju/yinlin/mertcftjp/data")
    out.mkdir(parents=True, exist_ok=True)
    song_runs = Counter(r["key"].split("/")[0] for r in runs)
    with open(out / "jp_same_pitch_runs.json", "w") as f:
        json.dump({"total_runs": len(runs), "runs": runs,
                   "song_run_counts": dict(song_runs)}, f, ensure_ascii=False, indent=1)
    print(f"全部 {len(runs)} 个实例已写入 {out/'jp_same_pitch_runs.json'}")
    print("\n按歌汇总（实例数前 20）:")
    for song, c in song_runs.most_common(20):
        print(f"   {c:>4}  {song}")

    print(f"\n前 {MAX_LIST} 个实例（按串长降序）:")
    for r in sorted(runs, key=lambda r: -r["n"])[:MAX_LIST]:
        d, base = r["key"].split("/")
        print(f"\n  {r['key']}   [{r['split']}]  midi={r['midi']}  d={r['duration_beat']}拍  "
              f"×{r['n']} 连")
        print(f"    onset_beat: {r['onset_beat']}")
        print(f"    onset_sec : {r['onset_sec']} → {r['offset_sec_last']}")
        print(f"    json : {SEG/d/f'{base}.json'}")
        print(f"    mid  : {SEG/d/f'{base}.mid'}")
        print(f"    wav  : {SEG/d/f'{base}_vocals.wav'}")


if __name__ == "__main__":
    main()
