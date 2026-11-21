"""把各次评测的预测 JSON + 对应 GT 导出成 .mid，供第三方评测。

输入（两种形状都支持）：
  A) eval_multi_tolerance.py --save-preds 的输出
     {"song_id": ..., "songs": {sid: {"pred_intervals": [[o,e],...],
                                      "pred_pitches_midi": [...]}}, "tolerance_sweep": {...}}
  B) 平铺的 {sid: [[onset, offset, midi], ...]}

MIDI 口径与 转录研究/6924研究/json_to_midi.py 一致：
pretty_midi 默认 120 BPM、480 tpq、单 "MELODY" 轨、velocity=100，音符时间即秒。

输出目录 export_midi/：
  gt/<gt_name>/<file>.mid          参考标签
  <arm>/<file>.mid                 各模型预测
  name_map.json                    文件名 ↔ 原始 song_id
  metrics_summary.json/.md         各 arm 的 tolerance sweep 指标
"""
import argparse
import json
import re
from pathlib import Path

import pretty_midi

JP = Path("/public_hw/home/cit_ylju/yinlin/mertcftjp")
M2 = Path("/public_hw/home/cit_ylju/yinlin/mert2cft")
MB = Path("/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline")

# (arm 目录名, 预测 JSON, GT 名, 说明)
ARMS = [
    ("pred_mirst500_mert2_ep6", M2 / "outputs/eval_mert2_ep6_test_tol.json",
     "mirst500_test", "MERT2+CFT (MIR-ST500 3src) ep6 -> MIR-ST500 test"),
    ("pred_mirst500_mert2_ep8", M2 / "outputs/eval_mert2_ep8_test_tol.json",
     "mirst500_test", "MERT2+CFT (MIR-ST500 3src) ep8 -> MIR-ST500 test"),
    ("pred_jp_jpmodel_ep18", JP / "outputs/eval_jp_ep18_test_tol.json",
     "jp_test", "MERT-v1+CFT (datajp 单源) ep18 -> datajp test"),
    ("pred_jp_mert2_ep8", JP / "outputs/eval_jp_cross_mert2.json",
     "jp_test", "MERT2+CFT (MIR-ST500 3src) ep8 -> datajp test"),
    ("pred_jp_hooktheory7src", JP / "outputs/eval_jp_cross_hooktheory7src.json",
     "jp_test", "MERT-v1+CFT (Hooktheory-6924 7src) ep10 -> datajp test"),
    ("pred_jp_mirst500shift3", JP / "outputs/eval_jp_cross_mirst500shift3.json",
     "jp_test", "MERT-v1+CFT (MIR-ST500 cum shift3) ep20 -> datajp test"),
]

# GT：标签文件 + 该数据集 test split 的 key 列表
GTS = {
    "jp_test": (
        JP / "data/jp_labels_segrel.json",
        Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits/test.txt"),
        "datajp test：463 段人声，标签为段级相对秒（已减 win_start）",
    ),
    "mirst500_test": (
        Path("/public_hw/home/cit_ylju/yinlin/cft研究/datasets/MIR-ST500_corrected.json"),
        JP / "splits_v11/test.txt",
        "MIR-ST500 test：100 首，标签为曲内绝对秒",
    ),
}


def safe_name(song_id: str) -> str:
    """song_id 可能含 / 和空格，转成安全文件名（GT 与 pred 用同一规则）。"""
    return re.sub(r"[^0-9A-Za-z_.\-\u4e00-\u9fff]+", "_", song_id.replace("/", "__"))


def write_midi(path: Path, notes) -> None:
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0, name="MELODY")
    for n in notes:
        o, off, p = float(n[0]), float(n[1]), float(n[2])
        if off <= o:
            off = o + 0.05
        inst.notes.append(pretty_midi.Note(start=o, end=off,
                                           pitch=int(round(p)), velocity=100))
    midi.instruments = [inst]
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def load_notes(obj):
    """从 preds JSON 的两种形状里取出 [[o,e,p], ...]。"""
    if isinstance(obj, dict) and "songs" in obj:
        out = {}
        for sid, v in obj["songs"].items():
            iv, pt = v["pred_intervals"], v["pred_pitches_midi"]
            out[sid] = [[float(a), float(b), float(p)] for (a, b), p in zip(iv, pt)]
        return out
    return {k: [[float(n[0]), float(n[1]), float(n[2])] for n in v]
            for k, v in obj.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(JP / "export_midi"))
    args = ap.parse_args()
    out_root = Path(args.out)

    name_map, summary, metrics = {}, {}, []

    # GT
    for gt_name, (label_path, split_path, desc) in GTS.items():
        labels = json.load(open(label_path))
        keys = [l.strip() for l in open(split_path) if l.strip()]
        gtdir = out_root / "gt" / gt_name
        n_notes = n_empty = 0
        for k in keys:
            notes = [[float(a), float(b), float(c)] for a, b, c in labels.get(k, [])]
            if not notes:
                n_empty += 1
            n_notes += len(notes)
            fn = safe_name(k)
            write_midi(gtdir / f"{fn}.mid", notes)
            name_map.setdefault(gt_name, {})[fn] = k
        summary[f"gt/{gt_name}"] = {"files": len(keys), "notes": n_notes,
                                    "empty": n_empty, "desc": desc}
        print(f"[gt] {gt_name}: {len(keys)} 个 .mid，{n_notes} 音符（空标签 {n_empty}）")

    # 预测
    for arm, json_path, gt_name, desc in ARMS:
        if not json_path.exists():
            print(f"[skip] {arm}: 缺少 {json_path}")
            summary[arm] = {"missing": str(json_path), "desc": desc}
            continue
        raw = json.load(open(json_path))
        preds = load_notes(raw)
        adir = out_root / arm
        n_notes = n_empty = 0
        for sid, notes in preds.items():
            if not notes:
                n_empty += 1
            n_notes += len(notes)
            fn = safe_name(sid)
            write_midi(adir / f"{fn}.mid", notes)
            name_map.setdefault(arm, {})[fn] = sid
        sweep = raw.get("tolerance_sweep") if isinstance(raw, dict) else None
        summary[arm] = {"files": len(preds), "notes": n_notes, "empty": n_empty,
                        "gt": f"gt/{gt_name}", "json": str(json_path), "desc": desc,
                        "checkpoint": raw.get("checkpoint") if isinstance(raw, dict) else None,
                        "decode_thresholds": raw.get("decode_thresholds") if isinstance(raw, dict) else None}
        print(f"[pred] {arm}: {len(preds)} 个 .mid，{n_notes} 音符（零预测 {n_empty}）")
        if sweep:
            metrics.append({"arm": arm, "desc": desc, "gt": gt_name, "sweep": sweep})

    with open(out_root / "name_map.json", "w") as f:
        json.dump(name_map, f, ensure_ascii=False, indent=1)
    with open(out_root / "metrics_summary.json", "w") as f:
        json.dump({"summary": summary, "metrics": metrics}, f, ensure_ascii=False, indent=1)

    lines = ["| arm | 说明 | GT | onset 50ms COnP | 100ms COnP | 150ms COnP |",
             "|---|---|---|---:|---:|---:|"]
    for m in metrics:
        sw = m["sweep"]
        def g(t):
            for k, v in sw.items():
                if abs(float(k) - t) < 1e-9:
                    return f"{v['COnP_f1']:.4f}"
            return "-"
        lines.append(f"| {m['arm']} | {m['desc']} | {m['gt']} | {g(0.05)} | {g(0.10)} | {g(0.15)} |")
    (out_root / "metrics_summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\n输出目录：{out_root}")


if __name__ == "__main__":
    main()
