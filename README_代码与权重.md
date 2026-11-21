# mertcftjp —— 代码与权重说明（给外部读者）

本文档面向**直接登录服务器读文件的人**，目标是让读者不用问作者就能找到代码、找到权重、
判断指标口径。所有路径都是绝对路径，可直接 `ls` / `cat`。

- 工程根目录：`/public_hw/home/cit_ylju/yinlin/mertcftjp`
- 最后更新：2026-09-14（权重训练于 2026-09-13）

---

## 0. 先看这三行

| 想找什么 | 去哪里 |
|---|---|
| **jp 数据集训练好的权重** | `/public_hw/home/cit_ylju/yinlin/mertcftjp/outputs/run_mert_cft_jp/20260913_151925_COnP/checkpoints/conp1_0.774670_epoch0018.pt` |
| 对应的配置 / 解码阈值 | `config_jp.yaml`，阈值 onset=0.85 frame=0.55 offset=0.20 |
| 对应指标（datajp test，onset 容差 50ms） | COn 0.8146 / COnP 0.7747 / COnPOff 0.6863 |

---

## 1. 权重清单

### 1.1 jp 自训模型（主结果）

目录：`/public_hw/home/cit_ylju/yinlin/mertcftjp/outputs/run_mert_cft_jp/20260913_151925_COnP/checkpoints/`

| 文件 | 大小 | 是什么 |
|---|---:|---|
| `conp1_0.774670_epoch0018.pt` | 1.22 GB | **推荐用这个**。epoch 18，按 test COnP 排名第 1 |
| `con1_0.814641_epoch0018.pt` | 1.22 GB | 同一个 epoch 18，按 test COn 排名第 1 |
| `conpoff1_0.686280_epoch0018.pt` | 1.22 GB | 同一个 epoch 18，按 test COnPOff 排名第 1 |
| `con2_0.810321_epoch0011.pt` | 1.22 GB | epoch 11，test COn 排名第 2 |
| `conp2_0.771375_epoch0011.pt` | 1.22 GB | epoch 11，test COnP 排名第 2 |
| `last_valconp0.757097_epoch0032.pt` | 1.22 GB | 最后一个 epoch（32），续训用；训练到第 33 epoch 被取消 |

要点：

1. **上面三个 epoch 18 的文件是同一份权重**（同一 inode 的三个硬链接，`ls -li` 可见 inode 都是
   `1001624754`），three 个名字只是「按三个不同指标排名」的结果，内容一模一样。读哪个都行。
   `con2/conp2`（epoch 11）同理，共享 inode `1001602991`。
2. ⚠️ **`export_midi/metrics_summary.json` 里给 jp 那条记录的 checkpoint 路径是失效的**：
   它写的是 `.../checkpoints/last_valconp0.766284_epoch0018.pt`，那是 epoch 18 当时的
   「last」文件，训练继续到 epoch 32 时被 `last_valconp0.757097_epoch0032.pt` 覆盖，**已不存在**。
   复现请改用 `conp1_0.774670_epoch0018.pt`（同一 epoch 18 的权重）。
   这一点已实测验证：`logs/jp_infer_full_175053.out` 就是用这个文件跑的，输出的 test 指标
   （0.814641 / 0.774670 / 0.686280）与记录完全一致。

文件里的权重键是 `model_state_dict`，另外带 `epoch`、`config` 等元信息。加载示例（须在计算节点跑，见 §5）：

```bash
cd /public_hw/home/cit_ylju/yinlin/mertcftjp
python -u eval_multi_tolerance_full.py \
  --config config_jp.yaml \
  --checkpoint outputs/run_mert_cft_jp/20260913_151925_COnP/checkpoints/conp1_0.774670_epoch0018.pt \
  --split test --onset 0.85 --frame 0.55 --offset 0.20 \
  --tolerances 0.05,0.10,0.15
```

### 1.2 跨数据集对照用到的权重（不是本工程训的，路径见下）

| 臂 | checkpoint 路径 | 阈值 (on/fr/off) |
|---|---|---|
| Hooktheory-6924 7src ep10 | `<本目录>/prev_runs/run_mert_hooktheory_6924_pitch_pm3_7src/20260720_073228_COnP/checkpoints/conp1_0.760998_epoch0010.pt` | 0.75/0.55/0.10 |
| MIR-ST500 cum shift3 ep20 | `/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline/outputs/run_mert_cumulative_shift3_splits_v11/20260907_175409_COnP/checkpoints/last_valconp0.836907_epoch0020.pt` | 0.80/0.60/0.20 |
| MERT2+CFT（MIR-ST500 3src）ep6 / ep8 | `/public_hw/home/cit_ylju/yinlin/mert2cft/outputs/run_mert2_cft_mix_pitch_3src/20260913_145928_COnP/checkpoints/conp1_0.820897_epoch0006.pt`、`last_valconp0.934772_epoch0008.pt` | 0.85/0.50/0.15、0.80/0.55/0.15 |

`prev_runs/` 下都是指向原目录的软链接（原目录权重总量太大，没复制）。

---

## 2. 指标（注意口径，别混用）

### 2.1 主结果：jp 自训 ep18 在 datajp test（463 段）上

| onset 容差 | COn | COnP | COnPOff |
|---|---:|---:|---:|
| 50 ms | 0.814641 | **0.774670** | 0.686280 |
| 100 ms | 0.857042 | 0.816572 | 0.718289 |
| 150 ms | 0.865460 | 0.826666 | 0.724829 |

同一权重在 val（433 段）上：

| onset 容差 | COn | COnP | COnPOff |
|---|---:|---:|---:|
| 50 ms | 0.826350 | 0.766284 | 0.677815 |
| 100 ms | 0.874428 | 0.810802 | 0.710295 |
| 150 ms | 0.880687 | 0.815996 | 0.714350 |

数据来源：`logs/jp_infer_full_175053.out`（test）、`logs/jp_infer_full_175052.out`（val）、
`export_midi/metrics_summary.json`（test，含逐容忍度）。原始评测 JSON：
`outputs/eval_jp_ep18_test_tol.json`。

**口径定义**（mir_eval `transcription.evaluate`）：pitch 容差固定 50 cents；
offset 容差 = 0.5 × onset 容差（mir_eval 默认）。COn = onset+pitch，
COnP = onset+pitch（不算 offset），COnPOff = onset+pitch+offset。

### 2.2 训练过程中的逐 epoch 记录

- `outputs/run_mert_cft_jp/20260913_151925_COnP/test_monitor.txt`：每次「刷新 val 最好」
  或每 40 epoch 跑一次全量 test 的记录。**最后一行就是 ep18 的 0.814641 / 0.774670 / 0.686280**，
  阈值 0.85/0.55/0.20 —— 与上表 50ms 一致。
- `logs/mert_jp_3h_174894.out`：完整训练日志（含每 epoch 的 val COnP、阈值搜索结果）。
- `outputs/run_mert_cft_jp/20260913_151925_COnP/logs/`：`train_stdout.log` + `tensorboard/`。

### 2.3 跨模型对比（同一 datajp test 上）

见 `export_midi/metrics_summary.md` / `.json`。摘要（COnP）：

| 臂 | 50 ms | 100 ms | 150 ms |
|---|---:|---:|---:|
| jp 自训 ep18 | 0.7747 | 0.8166 | 0.8267 |
| Hooktheory-6924 7src ep10 | 0.7548 | 0.8225 | 0.8360 |
| MIR-ST500 cum shift3 ep20 | 0.7038 | 0.8217 | 0.8397 |
| MERT2+CFT（MIR-ST500 3src）ep8 | 0.6816 | 0.8283 | 0.8491 |
| MERT2 ep6 → MIR-ST500 test（自数据集） | 0.8208 | 0.9123 | 0.9322 |

**跨数据集那几行没有在 datajp 上重调阈值**，用的是各模型自己 val 上的最优阈值，所以偏严。

---

## 3. 代码结构

### 3.1 主要文件

| 文件 | 作用 |
|---|---|
| `train_conp_v6_0415.py` | 训练主脚本（48 KB）。帧级 onset/frame/offset 三头，最优模型按 val COnP 选；含验证集阈值搜索（两阶段网格）、全曲 val/test 评测、checkpoint slot 排名、test monitor、断点续训 |
| `dataset.py` | `MIR_ST500_Dataset`。读 labels.json + splits，按 `segment_frames × hop_length` 切片，多数据源混训（`train_mix_sources`），自动重采样到 24 kHz |
| `model.py` | CFT v6 模型（33 KB）。wav2vec2 前端（默认 MERT-v1-95M）+ CFT 骨干；兼容 MERT2（25 Hz 自动插值到 40 Hz 网格） |
| `eval_multi_tolerance_full.py` | 一次解码、按多个 onset 容差重算指标；支持 `--split train/val/test`、`--save-preds` |
| `eval_multi_tolerance.py` | 同上，但 `--split` 只支持 val/test（两者差别仅此一处） |
| `eval_fixed_threshold.py` | 用固定阈值评测（不搜阈值） |
| `evaluate_github.py` | 对齐原论文 MERT-CFT 的评测脚本，`--tol` 可指定 onset 容差 |
| `infer_mert_cft_6924.py` | Hooktheory-6924 的推理导出脚本（输出 `{song_id: [[on, off, midi], ...]}`） |
| `dataset_tools/` | 数据侧脚本：标签段级对齐、统计、拍表重建检查、同音高边界/连音检查、MIDI 导出、Hooktheory 变调增强生成 |

### 3.2 模型与训练设置（来自 `config_jp.yaml`）

- 前端：MERT-v1-95M（`cft研究/pretrained/MERT-v1-95M`），`freeze_feature_encoder: true`，
  backbone **不冻结**（`backbone_learning_rate: 1e-05`）；带 temporal adapter。
- 骨干：CFT v6，`h_dim 128`、`conv_channels 32`、`num_cycles 2`、1 层 transformer；
  输出 `num_pitches 48`、`midi_min 36`（即 C2–B5，**超出范围的标签音会被静默丢弃**）。
- 网格：`sample_rate 24000`、`hop_length 600` → **25 ms/帧（40 Hz）**；`segment_frames 512`。
- 优化：batch 8、lr 1e-4、AMP、`onset_pos_weight 5.0`；阈值搜索每 2 epoch、12 进程。
- 规模：**100,126,576 参数**（≈100 M）。
- 本次训练：2026-09-13 15:19 起，跑到 epoch 32（33 未跑完）于 17:16 被取消，约 2 小时；
  最好一轮是 **epoch 18**。

### 3.3 数据（不用准备，都在本地，按目录读即可）

| 用途 | 目录 |
|---|---|
| jp 训练音频（449 首 / 5,439 段人声） | `/public_hw/home/cit_ylju/yinlin/dataset/datajp/seg/` |
| jp 标签（段级相对秒） | `<本目录>/data/jp_labels_segrel.json` |
| jp 划分 | `/public_hw/home/cit_ylju/yinlin/dataset/datajp/splits/`（train/val/test = 4543/433/463） |
| Hooktheory-6924 标签 / 音频 | `/public_hw/home/cit_ylju/yinlin/cft研究/定稿实验/hooktheory_madmom_rmvpe_6924/labels.json` / `/public_hw/home/cit_ylju/yinlin/cft研究/datasets/17548vocal/` |

读指标前过一眼这三条口径：

1. jp 的标签是 **madmom 拍表 + RMVPE 人声 F0 对齐**生成的谱面 MIDI（口径 `|f0 − midi| ≤ 1.5`
   半音），本身带节拍网格量化容差；第三方用严格 MIDI 口径（MV2H、partitura 逐帧等）评会偏低，
   这是标签口径差异，不是预测变差。
2. 训练时 onset 目标被展宽成 **±50 ms 的 0/1 平台**（`dataset.py:340`，写死），
   40 Hz 网格 = 25 ms/帧；这个 50 ms 在 `config_jp.yaml` 里没有开关。
3. jp 每段都在唱、**没有静音/间奏**，整曲推理对间奏段可能硬凑音符。

---

## 4. 怎么跑（必须通过 Slurm）

集群规则：登录节点只做文件读写，**任何程序都要提交到计算节点**；单作业时限 **最多 3 小时**。

```bash
cd /public_hw/home/cit_ylju/yinlin/mertcftjp
mkdir -p logs
SBATCH=/opt/gridview/slurm-2.3.3/bin/sbatch     # sbatch 不在默认 PATH

$SBATCH run_jp_smoke.slurm                       # 数据jp 冒烟
$SBATCH run_jp_3h.slurm                          # 数据jp 正式训练（3h）
$SBATCH run_jp_eval_tol.slurm                    # test 多容差评测
$SBATCH run_jp_eval_cross.slurm                  # 跨数据集评测（三臂）
$SBATCH run_jp_infer_full.sbatch val             # 全量推理并落 preds（train/val/test）
$SBATCH run_export_midi.sbatch                   # 导出第三方评测用的 MIDI
```

环境：`conda activate /public_hw/home/cit_ylju/conda_envs/mert_old_py312_cu121`
（导出 MIDI 那个脚本用 `a2s_quartets_h100`，因为只有它装了 pretty_midi）。
模型脚本里已设 `TRANSFORMERS_NO_TF=1`、`USE_TF=0`、`HF_HUB_OFFLINE=1`。

续训（3h 限制下长训练要跨作业）：

```bash
python -u train_conp_v6_0415.py --config config_jp.yaml \
  --resume outputs/run_mert_cft_jp/<ts>_COnP/checkpoints/last_valconp*_epoch*.pt
```

产出位置：每次启动会新建 `outputs/<run_dir>/<时间戳>_COnP/`，内含 `checkpoints/`、
`logs/`（含 `train_stdout.log`、`tensorboard/`）、`test_monitor.txt`。

---

## 5. 第三方评测用的 MIDI 包

`export_midi/`（同级还有 `mertcft_midi_review_20260913.zip`）：只有 MIDI，不含音频。

| 目录 | 内容 |
|---|---|
| `gt/jp_test/` | datajp test 463 段（标签已做段级对齐） |
| `gt/mirst500_test/` | MIR-ST500 test 100 首 |
| `pred_jp_jpmodel_ep18/` | **jp 自训 ep18 → datajp test** |
| `pred_jp_mert2_ep8/`、`pred_jp_hooktheory7src/`、`pred_jp_mirst500shift3/` | 跨数据集三臂 → datajp test |
| `pred_mirst500_mert2_ep6/`、`pred_mirst500_mert2_ep8/` | MERT2 → MIR-ST500 test |

格式：单轨 `MELODY`、velocity 100、120 BPM / 480 tpq，**音符时间即秒**；pred 与 GT 同名一一对应；
文件名 = song_id 里 `/` 换 `__`、其它特殊字符换 `_`，原名映射见 `name_map.json`。
只有空轨的文件表示该段没有输出音符，不是缺文件。

---

## 6. 已知问题 / 注意事项

1. **`--split train` 的全量推理会崩**：`dataset.py:314` 在 train 分支返回
   `(input, labels)` 两元组，而 `eval_multi_tolerance_full.py:71` 固定解三个值
   （`song_id` 只有全曲分支 `dataset.py:330` 才返回），报
   `ValueError: not enough values to unpack (expected 3, got 2)`。
   `logs/jp_infer_full_175051.err` 是这个崩溃的现场。要做 train 集预测（例如标签融合）得先修这个。
2. **checkpoint slot 实际是按 test 指标排名的**：`BEST_SLOT_RULES`（`train_conp_v6_0415.py:55`）
   用 test monitor 记录的 `COn/COnP/COnPOff` 排名填 `con1/conp1/conpoff1`，
   文件名里的数字就是 test 分数。而 `train_conp_v6_0415.py:906` 附近的注释写着「test 不参与
   最佳模型选择」——**注释与实际行为不一致**。也就是说 §1.1 里那个 ep18 是按
   test COnP 挑出来的，引用结果时请注意这一点。
3. **`export_midi/metrics_summary.json` 里 jp 那条的 checkpoint 路径已失效**（见 §1.1 第 2 点）。
4. **100 ms 容差的实验没有留下来**：2026-09-13 晚曾用 `onset_tolerance: 0.10` 训过一版，
   跑到 epoch 25 被取消（`logs/mert_jp_tol100_3h_175084.*`，运行目录
   `outputs/run_mert_cft_jp_tol100/20260913_213954_COnP/`、`outputs/run_mert_cft_jp_tol100_smoke/`）。
   当时为它加的 `config_jp_tol100*.yaml`、`run_jp_tol100_3h.slurm` 已删除，
   `dataset.py` / `train_conp_v6_0415.py` 也已还原——**这两个文件与同源 baseline
   `cft研究/定稿实验/mert_cft-main_baseline_baseline_25ms_baseline/` 逐字节一致（diff 为空）**，
   所以主线索就是 50 ms 口径，不要被上面那些 tol100 目录误导。100 ms 那版的指标**不能**和
   §2.1 的 50 ms 数字放在一起比。
5. `dataset.py:8` 的注释、`config_jp.yaml` 里都没有容差开关；想换口径需要改
   `dataset.py:340`（标签展宽）和 `train_conp_v6_0415.py:453`（训练内评测容差，默认 0.05），
   两处都有硬编码。
6. MIDI 音域硬编码 `MIDI_MIN=36 / MIDI_MAX=83`（`dataset.py:22`），范围外的标签音被静默丢弃。
