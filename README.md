# mertcftjp — MERT-CFT 在 Hooktheory-6924 上的训练（新数据集模板）

> 给外部读者的**代码与权重清单**（主结果权重路径、指标口径、已知问题）：见
> [`README_代码与权重.md`](./README_代码与权重.md)。

从 `cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline` 搬过来的 Hooktheory-6924
训练工程：MERT-v1-95M 前端 + CFT v6 骨干，帧级 onset/frame/offset，24kHz / hop 600（40 Hz）。

代码与 baseline 同源；`model.py` 用的是 `mert2cft` 里那份**双兼容超集**——指向
`MERT-v1-95M` 时行为和原版一致，指向 `/public_hw/home/cit_ylju/yinlin/mert2` 时就能换成
MERT2（25Hz 自动插值到 40Hz 网格），另有 `wav2vec_freeze_backbone` 开关。

> 同目录的 `README_mert_cft_handoff.md` 是原先跟着一起进来的 baseline 交接说明（描述的是
> MIR-ST500 那次 run，里面的 `config_mert_base.yaml` / `run_records/` / `splits_v11/` 在本目录并不存在），
> 保留作参考，不是本目录的说明。

## 老的 Hooktheory 训练在哪

**代码/配置/脚本**已复制到本目录。**权重和日志**体量大（三个 run 共 ~17G），没复制，
改为在 `prev_runs/` 下做软链接指向原目录：

| run | 目录 | 最好一轮（test monitor，全测试集） |
|---|---|---|
| 单源 1src | `prev_runs/run_mert_hooktheory_6924_1src/20260719_134320_COnP` | epoch 6：COn 0.7849 / COnP 0.7477 / COnPOff 0.5944 |
| 单源（第二次） | `prev_runs/run_mert_hooktheory_6924_1src/20260725_201730_COnP` | epoch 6：COn 0.7797 / COnP 0.7452 / COnPOff 0.6014 |
| **7src pitch±1~3** | `prev_runs/run_mert_hooktheory_6924_pitch_pm3_7src/20260720_073228_COnP` | **epoch 10：COn 0.7931 / COnP 0.7610 / COnPOff 0.6295** ← 最好 |
| no-CFT 消融 | `prev_runs/run_mert_hooktheory_6924_1src_no_cft/20260727_101517_COnP` | epoch 2，基本没训起来，只作对照 |
| smoke | `prev_runs/smoke_mert_hooktheory_6924/` | 1 epoch，仅验证流程 |

每个 run 的 `checkpoints/` 里有 `con1_*_epoch*.pt`（按 COn 选）、`conp1_*_epoch*.pt`（按 COnP 选）、
`conpoff1_*_epoch*.pt`，以及续训用的 `last_valconp*_epoch*.pt`（单个 700M~1.2G）。
原目录：`/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline/outputs/`。

## 数据集（Hooktheory-6924）

- 标签：`/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/hooktheory_madmom_rmvpe_6924/labels.json`（7.5M）
- 划分：同目录 `splits/{train,val,test}.txt`，5540 / 692 / 692
- 音频：`/public_hw/home/cit_ylju/yinlin/cft研究/datasets/17548vocal/`，17584 个 `{sid}_vocals.flac`
- 变调增强：`.../datasets/hooktheory_6924增强/pitch_shift_{1,2,3}/{plus,minus}/`，各 5540 条（只对 train 做）
- 数据集说明/统计/增强脚本：`dataset_tools/`（含 `hooktheory_dataset_README.md`、`stats.json`、
  `generate_hooktheory_pitch_aug.py` + 它的 slurm）

## datajp（新数据集，已接好）

`/public_hw/home/cit_ylju/yinlin/dataset/datajp`（10074_amt_v1）：449 首 / 5,439 段人声，
split 4543 / 433 / 463，单源、无变调增强。标签是 madmom 拍表 + RMVPE 人声 F0 对齐出来的
谱面 MIDI（`|f0 − midi| ≤ 1.5` 半音口径），也就是**贴在 vocal 轨上**。

两个必须注意的点：

1. **标签要减 `win_start`**：`labels.json` 的 onset/offset 是**原曲绝对秒**，而
   `seg/` 下的 wav 是 `manifest.csv` 里 `[win_start, win_end]` 裁出来的窗口。直接配音频会
   整体偏移十几秒。`dataset_tools/align_jp_labels.py` 做转换，产物 `data/jp_labels_segrel.json`：
   5,439 段 / 118,621 音符，零丢弃、零裁剪；MIDI 实测 41–80（全部落在模型 36–83 内）；
   三个 split 音频/标签零缺失；仅 62 个 key 的 offset 超出音频 2.5ms 级（浮点取整，无影响）。
   审计明细：`data/jp_labels_audit.json`。改过 manifest/labels 后重跑：`sbatch run_jp_labels_align.sbatch`。
2. **音频是 22050Hz 人声段**：路径 `datajp/seg/{sid}_{歌名}/{段名}_vocals.wav`，key 形如
   `{sid}_{歌名}/{段名}`，所以 `audio_dir` 指 `datajp/seg/` 就正好命中 dataset.py 的
   `{key}_vocals.wav` 候选，dataloader 会重采样到 24000。

配置 `config_jp.yaml`（正式）/ `config_jp_smoke.yaml`（冒烟），脚本 `run_jp_3h.slurm` /
`run_jp_smoke.slurm`。注意该数据集每段都在唱、没有静音/间奏（其 README 第 119 行自己指出的
限制），整曲推理时对间奏段可能硬凑音符。

## 换新数据集要改什么

只要数据格式和 Hooktheory/MIR-ST500 一样，**`dataset.py` 不用改**：

1. **labels.json**：`{song_id: [[onset_sec, offset_sec, midi], ...]}`，时间是**秒**。
2. **splits/**：`train.txt` / `val.txt` / `test.txt`，每行一个 song_id，必须与 labels 的 key 对得上。
3. **音频**：`dataset.py::_resolve_audio_path` 按此顺序查找，命中第一个就用 ——
   `{sid}_vocals.flac` → `{sid}.flac` → `{sid}_vocals.mp3` → `{sid}_vocals.wav` → `{sid}.mp3`
   → `{sid}.wav` → `{sid}/Vocal.wav`。任意采样率会自动重采样到 24000；任意时长都会按
   `segment_frames × hop_length` 切片，只有含音符的片段进训练索引（另加 15% 随机片段）。
4. **config 改这几处**（以 `config_hooktheory_6924_pitch_pm3_7src.yaml` 为模板）：
   `data.audio_dir`、`data.label_path`、`data.splits_dir`、`data.train_mix_sources[*]`（每个源三个路径）、
   `training.run_dir`。单源训练只留一个 `train_mix_sources` 条目（参考 `config_hooktheory_6924_1src.yaml`）。
5. **注意 MIDI 范围**：`dataset.py` 里硬编码 `MIDI_MIN=36, MIDI_MAX=83`（C2–B5，48 个音高），
   超出范围的标签音会**被静默丢弃**（Hooktheory 原始标签跨 29–87，有 6 个音在范围外）。
   新数据集音域更宽的话，要么裁掉，要么同步改 `dataset.py` 的 `MIDI_MIN/MAX` 与
   `model.num_pitches` / `model.midi_min`。

## 怎么跑

```bash
export PATH=/opt/gridview/slurm-2.3.3/bin:$PATH
cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs

sbatch run_mert_hooktheory_6924_smoke.slurm                       # 冒烟
sbatch run_mert_hooktheory_6924_pitch_pm3_7src_3h_any_h100.slurm  # 7src 变调增强（3h）
sbatch run_mert_hooktheory_6924_1src_2h_any_h100.slurm            # 单源对照

sbatch run_jp_smoke.slurm                                         # datajp 冒烟
sbatch run_jp_3h.slurm                                            # datajp 正式训练（3h）
```

续训（作业时限按集群规则 ≤3h，长训练要跨作业）：

```bash
python -u train_conp_v6_0415.py --config <cfg> \
  --resume <run_dir>/<ts>_COnP/checkpoints/last_valconp*_epoch*.pt
```

## 其它

- 评测口径以训练内的 test monitor / `evaluate_github.py`（全测试集）为准；换 checkpoint 只改
  `--checkpoint_path`。
- `infer_mert_cft_6924.py` 是 Hooktheory-6924 的推理导出脚本，换数据集要改里面的路径。
- 想用 MERT2 前端（复刻 `mert2cft` 那套）：把 config 的 `wav2vec_path` 改成
  `/public_hw/home/cit_ylju/yinlin/mert2`，按需加 `wav2vec_freeze_backbone: true`（冻结 632M
  底座、只训 CFT），其它键不用动。
