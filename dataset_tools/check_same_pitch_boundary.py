"""判定"零间隙同音相邻"到底是几个音：用音频本身做判据。

标签是"对齐后的谱面"，判不了；但每个段都有 _vocals.wav 和 rmvpe F0（100Hz），
所以看边界处有没有"重新起音"的痕迹：
  * 能量凹陷：边界 ±60ms 的 RMS 最小值 相对 ±80~250ms 两侧的 RMS 均值，掉了几 dB
  * F0 断点：边界 ±80ms 内 rmvpe 未 voiced（f0<=0）的帧数

三组对照：
  A) 同音相邻（零间隙）—— 待判定：如果它像"音符内部"就是一气延下去，像"不同音高边界"就是真三个音
  B) 不同音高相邻（零间隙）—— 真·两个音的参照
  C) 音符内部中点 —— 无边界参照
"""
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SEG = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg")
SPLITS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits")
N_PER_SPLIT = 120
HOP = 0.01          # 10ms RMS 帧
WIN = 0.025


def rms_env(x, sr):
    step = int(round(HOP * sr))
    win = int(round(WIN * sr))
    n = max(1, (len(x) - win) // step + 1)
    idx = np.arange(n) * step
    sq = x.astype(np.float64) ** 2
    c = np.concatenate([[0.0], np.cumsum(sq)])
    e = (c[idx + win] - c[idx]) / win
    return np.sqrt(np.maximum(e, 1e-12)), step


def dip_db(env, step, sr, t):
    def rms(t0, t1):
        i0 = max(0, int(round(t0 / HOP)))
        i1 = min(len(env), int(round(t1 / HOP)))
        return env[i0:i1].mean() if i1 > i0 else np.nan
    center = np.nanmin(env[max(0, int((t - 0.06) / HOP)):max(1, int((t + 0.06) / HOP))])
    flank = np.nanmean([rms(t - 0.25, t - 0.08), rms(t + 0.08, t + 0.25)])
    if not np.isfinite(center) or not np.isfinite(flank) or flank <= 0:
        return None
    return 20 * np.log10(max(center, 1e-12) / flank)


def unvoiced_near(f0, t):
    if f0 is None or len(f0) == 0:
        return None
    i0 = max(0, int((t - 0.08) * 100))
    i1 = min(len(f0), int((t + 0.08) * 100))
    if i1 <= i0:
        return None
    seg = np.asarray(f0[i0:i1], dtype=np.float64)
    return int((seg <= 0).sum())


def main():
    groups = {"同音相邻(同时值)": [], "同音相邻(异时值)": [], "异音高相邻": [], "音符内部": []}
    f0_groups = {k: [] for k in groups}
    examples = []

    for split in ("train", "val", "test"):
        keys = [l.strip() for l in open(SPLITS / f"{split}.txt") if l.strip()][:N_PER_SPLIT]
        for k in keys:
            d, base = k.split("/")
            jf, df = SEG / d / f"{base}.json", SEG / d / f"{base}_data.json"
            wf = SEG / d / f"{base}_vocals.wav"
            if not (jf.exists() and wf.exists()):
                continue
            js = json.load(open(jf))
            win_start = float(js["window"][0])
            notes = sorted(js["notes"], key=lambda x: float(x["onset_sec"]))
            f0 = None
            if df.exists():
                f0 = json.load(open(df)).get("rmvpe")
            try:
                sr, x = wavfile.read(wf)
            except Exception:
                continue
            x = np.asarray(x, dtype=np.float32)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if np.issubdtype(np.asarray(x).dtype, np.integer) or x.dtype != np.float32:
                x = x.astype(np.float32) / 32768.0
            env, step = rms_env(x, sr)

            for a, b in zip(notes, notes[1:]):
                gap = float(b["onset_sec"]) - float(a["offset_sec"])
                if gap > 0.05:
                    continue
                t = (float(a["offset_sec"]) + float(b["onset_sec"])) / 2 - win_start
                dv = dip_db(env, step, sr, t)
                if dv is None:
                    continue
                uv = unvoiced_near(f0, t)
                same = int(a["midi"]) == int(b["midi"])
                if same:
                    key = ("同音相邻(同时值)"
                           if abs(float(a["duration_beat"]) - float(b["duration_beat"])) < 1e-6
                           else "同音相邻(异时值)")
                else:
                    key = "异音高相邻"
                groups[key].append(dv)
                if uv is not None:
                    f0_groups[key].append(uv)
                if same and len(examples) < 400:
                    examples.append({"key": k, "t_sec": round(t + win_start, 3),
                                     "midi": int(a["midi"]), "dip_db": round(dv, 1), "unvoiced": uv})

            for nt in notes:
                if float(nt["duration_beat"]) < 0.5:
                    continue
                t = (float(nt["onset_sec"]) + float(nt["offset_sec"])) / 2 - win_start
                dv = dip_db(env, step, sr, t)
                if dv is not None:
                    groups["音符内部"].append(dv)
                    uv = unvoiced_near(f0, t)
                    if uv is not None:
                        f0_groups["音符内部"].append(uv)

    print(f"{'组':<18} {'n':>5} {'dip中位':>9} {'dip p25':>8} {'dip p75':>8} "
          f"{'dip<-3dB':>9} {'dip<-6dB':>9} {'未voiced帧中位':>13}")
    for g, vals in groups.items():
        if not vals:
            continue
        v = np.array(vals)
        fv = np.array(f0_groups[g]) if f0_groups[g] else np.array([np.nan])
        print(f"{g:<18} {len(v):>5} {np.median(v):>9.1f} {np.percentile(v,25):>8.1f} "
              f"{np.percentile(v,75):>8.1f} {100*(v<-3).mean():>8.1f}% {100*(v<-6).mean():>8.1f}% "
              f"{np.nanmedian(fv):>13.1f}")

    ex = sorted(examples, key=lambda e: e["dip_db"])
    print("\n最像'重新起音'的 5 个同音边界:")
    for e in ex[:5]:
        print("   ", e)
    print("最像'一气延下去'的 5 个同音边界:")
    for e in ex[-5:]:
        print("   ", e)


if __name__ == "__main__":
    main()
