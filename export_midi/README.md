# MERT-CFT 预测 MIDI（第三方评测用）

只有 MIDI 文件，**不含音频/人声**。`gt/` 是参考标签，其余 `pred_*` 是各模型预测，
**pred 与 GT 文件名一一对应**，直接按目录成对比较即可。

## 目录

| 目录 | 内容 |
|---|---|
| `gt/jp_test/` | datajp（10074_amt_v1）test：463 段人声，标签已做段级对齐 |
| `gt/mirst500_test/` | MIR-ST500 test：100 首 |
| `pred_mirst500_mert2_ep6/` | MERT2+CFT（MIR-ST500 3src）ep6 → MIR-ST500 test |
| `pred_mirst500_mert2_ep8/` | 同上，ep8 |
| `pred_jp_jpmodel_ep18/` | MERT-v1-95M+CFT（datajp 单源）ep18 → datajp test ← **jp 自训模型** |
| `pred_jp_mert2_ep8/` | MERT2+CFT（MIR-ST500 3src）ep8 → datajp test |
| `pred_jp_hooktheory7src/` | MERT-v1-95M+CFT（Hooktheory-6924 7src）ep10 → datajp test |
| `pred_jp_mirst500shift3/` | MERT-v1-95M+CFT（MIR-ST500 cum shift3）ep20 → datajp test |

每个目录里的 .mid 数与该 split 的段/曲数相同（jp 463，MIR-ST500 100）；某个文件若只有空轨，
表示模型在该段没输出音符，不是缺文件。

## 文件格式

- 单轨 `MELODY`，velocity 100，pretty_midi 默认 120 BPM / 480 tpq，**音符时间即秒**。
- 文件名 = song_id 里的 `/` 换成 `__`、其它特殊字符换成 `_`；原名↔文件名映射见 `name_map.json`。

## 我们这边的指标（mir_eval 口径，pitch_tolerance=50 cents，offset_tol=0.5×onset_tol）

| arm | onset 50ms | 100ms | 150ms |（COnP F1）|
|---|---:|---:|---:|
| pred_mirst500_mert2_ep6 | 0.8208 | 0.9123 | 0.9322 |
| pred_mirst500_mert2_ep8 | 0.8098 | 0.9094 | 0.9310 |
| pred_jp_jpmodel_ep18 | 0.7747 | 0.8166 | 0.8267 |
| pred_jp_mert2_ep8 | 0.6816 | 0.8283 | 0.8491 |
| pred_jp_hooktheory7src | 0.7548 | 0.8225 | 0.8360 |
| pred_jp_mirst500shift3 | 0.7038 | 0.8217 | 0.8397 |

COn = onset+pitch；COnP = onset+pitch（不算 offset）；COnPOff = onset+pitch+offset。
解码阈值是各模型在自己 val 上搜出来的，**跨数据集那几行没有在 jp 上重调**，所以偏严。

## 两点提醒

1. **标签本身有容差**：datajp 的标签是 madmom 拍表 + RMVPE 人声 F0 对齐出来的谱面 MIDI
   （`|f0−midi| ≤ 1.5` 半音口径），评测网格 25ms（40Hz）。第三方若按严格 MIDI 精度
   （如 MV2H、partitura 逐帧）评，数字会比上表低，这是标签口径差异，不是预测变差。
2. 每个 arm 的 checkpoint 路径、解码阈值、逐容忍度指标见 `metrics_summary.json`。
