"""确认 datajp 的标签序列里"延音/连音"是否被显式区分。

判据：`{base}.json`（训练标签来源）的音符数是否等于 `{base}.mid`（谱面）的音符数。
  相等 → labels 就是谱面的音符事件，延音=1 个事件、连音=n 个事件，
         那么"零间隙同音对"全部是真连音（必须出两个 token），不是被拆开的延音。
  不等 → 有拆/并，需要按 onset_beat 进一步判断。

顺带统计 duration_beat 的取值分布（时值词表该开多大）。
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

import pretty_midi

SEG = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg")
SPLITS = Path("/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits")
N_SAMPLE = 300

def main():
    keys = []
    for split in ("train", "val", "test"):
        ks = [l.strip() for l in open(SPLITS / f"{split}.txt") if l.strip()]
        keys += ks[: N_SAMPLE // 3]

    n_equal = n_diff = n_missing = 0
    diff_examples = []
    dur_beats = Counter()
    n_notes_json = n_notes_mid = 0
    adjacent_same_pitch = 0
    asn_distinct_onset = 0
    asn_same_onset = 0
    same_pitch_same_dur = 0
    midi_note_count_sample = []

    for k in keys:
        d, base = k.split("/")
        jf = SEG / d / f"{base}.json"
        mf = SEG / d / f"{base}.mid"
        if not (jf.exists() and mf.exists()):
            n_missing += 1
            continue
        js = json.load(open(jf))
        notes = js["notes"]
        n_notes_json += len(notes)
        for nt in notes:
            dur_beats[round(float(nt["duration_beat"]), 4)] += 1
        # 零间隙同音对（按 onset_sec 排序）
        s = sorted(notes, key=lambda x: float(x["onset_sec"]))
        for a, b in zip(s, s[1:]):
            if int(a["midi"]) == int(b["midi"]) and float(b["onset_sec"]) - float(a["offset_sec"]) <= 0:
                adjacent_same_pitch += 1
                if abs(float(a["onset_beat"]) - float(b["onset_beat"])) > 1e-6:
                    asn_distinct_onset += 1
                else:
                    asn_same_onset += 1
                if abs(float(a["duration_beat"]) - float(b["duration_beat"])) < 1e-6:
                    same_pitch_same_dur += 1
        # 谱面 MIDI
        try:
            pm = pretty_midi.PrettyMIDI(str(mf))
            mid_notes = [nn for inst in pm.instruments for nn in inst.notes]
        except Exception as e:
            n_missing += 1
            continue
        n_notes_mid += len(mid_notes)
        midi_note_count_sample.append(len(mid_notes))
        if len(mid_notes) == len(notes):
            n_equal += 1
        else:
            n_diff += 1
            if len(diff_examples) < 10:
                diff_examples.append({"key": k, "json_notes": len(notes),
                                      "mid_notes": len(mid_notes)})

    print(f"抽样 keys: {len(keys)}  (缺失 {n_missing})")
    print(f"音符数 相等 {n_equal} / 不等 {n_diff}")
    print(f"json 音符总数 {n_notes_json}   mid 音符总数 {n_notes_mid}")
    print(f"零间隙同音对 {adjacent_same_pitch}：其中 onset_beat 不同 {asn_distinct_onset}"
          f" / 相同 {asn_same_onset}")
    print(f"  其中 duration_beat 也相同（(pitch,时值)词表下仍需 blank 分隔）: "
          f"{same_pitch_same_dur}"
          f"  ({100.0 * same_pitch_same_dur / max(1, adjacent_same_pitch):.1f}%)")
    print(f"duration_beat 取值分布（前 12）: {dur_beats.most_common(12)}")
    print(f"mid 音符数分布: min={min(midi_note_count_sample, default=0)} "
          f"med={st.median(midi_note_count_sample) if midi_note_count_sample else 0} "
          f"max={max(midi_note_count_sample, default=0)}")
    if diff_examples:
        print("不等的例子:")
        for e in diff_examples:
            print("   ", e)


if __name__ == "__main__":
    main()
