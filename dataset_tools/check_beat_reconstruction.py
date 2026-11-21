"""拍表重建时间轴的精度上限：只用 beats + 符号序列，能多准地"叠回来"。

对每段抽样的音符，比较"演唱实际 onset/offset"与"由拍表推出"的时间：
  A) raw  : 直接用 _data.json 的 beats（[time, beat_idx]）线性插值 audio_beat
  B) fit  : 每段用该段所有音符最小二乘拟合 time ≈ a*audio_beat + b（理想上界，给了 2 个自由度）
偏差 = 实际时间 − 重建时间；把 |偏差| 的分位数和落在 25/50/100ms 内的比例报出来，
对照评测容差（COn 是 50ms 级）看这条路够不够。
"""
import json
import statistics as st
from pathlib import Path

SEG = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg")
SPLITS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits")
N_PER_SPLIT = 70


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def beat_map(beats):
    """[time, idx] 列表 → 单调函数 idx→time（线性插值）。"""
    pts = sorted((float(b[1]), float(b[0])) for b in beats)
    if len(pts) < 2:
        return None
    def f(idx):
        if idx <= pts[0][0]:
            lo, hi = pts[0], pts[1]
        elif idx >= pts[-1][0]:
            lo, hi = pts[-2], pts[-1]
        else:
            lo = hi = None
            for a, b in zip(pts, pts[1:]):
                if a[0] <= idx <= b[0]:
                    lo, hi = a, b
                    break
        if hi[0] == lo[0]:
            return lo[1]
        return lo[1] + (idx - lo[0]) * (hi[1] - lo[1]) / (hi[0] - lo[0])
    return f


def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return a, my - a * mx


def main():
    keys = []
    for split in ("train", "val", "test"):
        ks = [l.strip() for l in open(SPLITS / f"{split}.txt") if l.strip()]
        keys += ks[:N_PER_SPLIT]

    raw_dev_on, fit_dev_on = [], []
    raw_dev_off, fit_dev_off = [], []
    n_ok = 0
    slope_ratio = []
    for k in keys:
        d, base = k.split("/")
        jf, df = SEG / d / f"{base}.json", SEG / d / f"{base}_data.json"
        if not (jf.exists() and df.exists()):
            continue
        notes = json.load(open(jf))["notes"]
        beats = json.load(open(df)).get("beats") or []
        f = beat_map(beats)
        if f is None or len(notes) < 4:
            continue
        n_ok += 1
        # raw
        for nt in notes:
            raw_dev_on.append(float(nt["onset_sec"]) - f(float(nt["audio_beat"])))
            raw_dev_off.append(float(nt["offset_sec"]) - f(float(nt["offset_beat"])))
        # affine fit（oracle）
        ab = [float(nt["audio_beat"]) for nt in notes]
        on = [float(nt["onset_sec"]) for nt in notes]
        a, b = linfit(ab, on)
        for nt in notes:
            fit_dev_on.append(float(nt["onset_sec"]) - (a * float(nt["audio_beat"]) + b))
            fit_dev_off.append(float(nt["offset_sec"]) - (a * float(nt["offset_beat"]) + b))
        # 拟合斜率 vs 拍表自身斜率
        pts = sorted((float(x[1]), float(x[0])) for x in beats)
        if pts[-1][0] > pts[0][0]:
            slope_ratio.append(a / ((pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])))

    print(f"可用段数 {n_ok}，音符 {len(raw_dev_on)}")
    for name, devs in (("onset raw", raw_dev_on), ("onset affine-fit(上界)", fit_dev_on),
                       ("offset raw", raw_dev_off), ("offset affine-fit(上界)", fit_dev_off)):
        a = [abs(x) for x in devs]
        print(f"\n[{name}] 偏差(实际−重建) 中位={st.median(devs)*1000:+.0f}ms  "
              f"|偏差| 中位={st.median(a)*1000:.0f}ms  p75={pct(a,0.75)*1000:.0f}ms  "
              f"p90={pct(a,0.90)*1000:.0f}ms  p95={pct(a,0.95)*1000:.0f}ms")
        for tol in (0.025, 0.05, 0.1):
            frac = 100.0 * sum(1 for x in a if x <= tol) / len(a)
            print(f"    |偏差| ≤ {tol*1000:.0f}ms 的比例: {frac:.1f}%")
    if slope_ratio:
        print(f"\n拟合斜率 / 拍表斜率 的中位数: {st.median(slope_ratio):.4f}")


if __name__ == "__main__":
    main()
