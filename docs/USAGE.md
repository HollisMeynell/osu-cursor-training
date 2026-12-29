# 单机端到端训练使用指南（`just`）

本文说明如何在一台已安装 osu!lazer 的电脑上，使用仓库根目录的 [Justfile](../Justfile) 跑完「导出清单 → 构建数据集 → CPU 训练 → 运动统计评估 → 导出模型」全流程，拿到可直接交给预览器（Rust / WASM）使用的 `model.bin` 和对照数据。

> **安全说明**：读取 `client.realm` 时会自动复制临时只读快照并在退出时清理，**不会修改、迁移或锁住原 osu!lazer 数据库**。仍建议在导出清单前先关闭 osu!lazer，以获得完全一致的快照。

---

## Web preview

已训练好模型时, 只需要自己训练的可信 `best.pt` 和一张 Standard NoMod `.osu`, 不需要回放或数据集. 将 `osu-beatmap-preview` 的 `feature/neural-preview` 分支放在本仓库同级目录, 并按[播放器构建说明](https://github.com/HollisMeynell/osu-beatmap-preview/blob/feature/neural-preview/crates/osu-beatmap-preview-web/README.md)准备环境.

```sh
just preview-build  # 首次使用或播放器代码更新后执行
just preview-web latest "path/to/map.osu"  # latest 对应 runs/latest/best.pt
```

打开 http://127.0.0.1:8787 加载同一张谱面, 在播放设置的 `画面 > 其他 > 导入轨迹 JSON` 选择 `runs/latest/previews/map.trajectory.json`. 播放器不校验谱面身份. 在同一时间点切换 `human` 和 `neural` 对比. 轨迹从 V2 推理结果重采样, 转盘和休息等未预测区间及按键沿用 Human. 若要看生成的按键, 在回放模式加载同目录的 `.osr`.

播放器运行期间, 可另开终端重新生成并导入轨迹, 不需要重启服务:

```sh
just preview-osu latest "path/to/map.osu"
```

## 1. 环境准备

在仓库根目录执行前，确认本机已安装以下工具：

| 工具 | 用途 | 最低要求 |
|---|---|---|
| `just` | 统一任务入口 | 任意近期版本 |
| `.NET SDK` | 运行 `catalog` 读取 Realm 数据库 | .NET 8.0+ |
| `Rust / cargo` | 运行 `prepare` 解析谱面与回放 | 稳定版 Rust（支持 edition 2024） |
| `uv` | 自动管理 Python 3.14 虚拟环境与 CPU PyTorch | 任意近期版本 |

查看所有可用配方：

```sh
just --list
```

### 命令速查

以下命令均在仓库根目录执行。方括号表示可省略的位置参数，执行时不用输入括号。最后一列列出可以追加选项的子命令。

| 命令 | 默认路径或行为 | 追加选项传给 |
|---|---|---|
| `just catalog-stats` | 统计匹配成绩，不写清单 | `stats` |
| `just catalog [out]` | 写入 `data/catalog` | `export`（清单） |
| `just prepare-inspect [manifest]` | 检查 `data/catalog/manifest.jsonl` | `inspect` |
| `just prepare [manifest] [out]` | 读取同一默认清单，写入 `data/dataset` | `build` |
| `just trainer-sync` | 按锁文件同步训练环境 | 无 |
| `just train [dataset]` | 读取 `data/dataset`，自动创建带时间戳的运行目录 | `train.py` |
| `just train-all [run_name] [dataset]` | 读取 `data/dataset`，训练、评估并导出到 `runs/latest/` 下 | 仅 `train.py` |
| `just evaluate run_dir [dataset]` | 用 `data/dataset` 评估指定运行目录 | `evaluate.py` |
| `just export run_dir [dataset]` | 默认从 `data/dataset` 取对照样本，写入 `run_dir/export/` | `export.py` |
| `just preview run_name beatmap_id` | 在 `runs/<run_name>/previews/` 生成回放 | 无 |
| `just build-cs-win` | 发布 Windows x64 版清单工具 | 无 |

**追加选项前要填齐前面的位置参数**，即使使用默认路径也一样。例如，训练一轮用 `just train data/dataset --epochs 1`。可用 `just --dry-run train data/dataset --epochs 1` 查看展开后的命令，不启动训练。

`run_name` 只填名称（如 `exp1`），`run_dir` 填目录路径（如 `runs/exp1`）。直接运行 `just` 会执行首个配方 `build-cs-win`。

---

## 2. 一键流程速览

如果一切使用默认路径，在仓库根目录依次执行以下 4 条命令即可跑完全程并拿到最终产物：

```sh
# 0. 同步锁定的 Python / CPU PyTorch 环境（首次运行或换机器时执行一次）
just trainer-sync

# 1. 从本机 osu!lazer 导出成绩清单到 data/catalog/
just catalog data/catalog --min-stars 3.0 --max-stars 6.5 --min-acc 90

# 2. 解析谱面与回放，生成二进制数据集到 data/dataset/
just prepare

# 3. CPU 训练 + 验证集运动统计评估 + 导出 model.bin 到 runs/exp1/export/
just train-all exp1
```

最终产物位于 `runs/exp1/export/`。

---

## 3. 分步说明与常用参数

### 第 0 步：同步训练环境

```sh
just trainer-sync
```

该命令执行 `uv sync --project trainer --locked`，依据 `trainer/uv.lock` 与 `trainer/.python-version` 安装 CPU 版 PyTorch 与 NumPy，无需手动配置虚拟环境或 CUDA。

---

### 第 1 步：导出本地 osu!lazer 成绩清单（`catalog`）

Windows 下工具会自动定位 `%APPDATA%\osu`（并自动读取 `storage.ini` 中的 `FullPath` 重定向目录）。
如果在 Linux、macOS 或自定义路径下，请显式传入 `--data-dir <lazer 数据目录>`。

先预览筛选后的成绩数量（不写文件）：

```sh
# Windows 自动定位目录示例
just catalog-stats --min-stars 3.0 --max-stars 6.5 --min-acc 90

# 手动指定目录示例（Linux / 自定义位置）
just catalog-stats --data-dir /path/to/lazer --min-stars 3.0 --max-stars 6.5 --min-acc 90
```

确认数量合适后导出到 `data/catalog/`：

```sh
# 常规导出：3.0 ~ 6.5 星、ACC >= 90%、时长 >= 30 秒
just catalog data/catalog --min-stars 3.0 --max-stars 6.5 --min-acc 90 --min-length 30

# 分星级抽样示例：每 0.5* 一档，按 ACC 降序各取前 2000 条
just catalog data/catalog --min-stars 3.0 --max-stars 6.5 --min-acc 90 --min-length 30 --sort acc --star-bucket 0.5 --per-bucket-limit 2000
```

常用筛选参数（`catalog-stats` 与 `catalog` 通用）：
- `--data-dir <path>`：显式指定 osu!lazer 数据目录或 `client.realm` 路径（也可设置环境变量 `OSU_LAZER_DATA_DIR`）
- `--min-stars` / `--max-stars`：原谱面 Standard 星级范围（含边界）
- `--min-acc` / `--max-acc`：准确率百分数 `0..100`（导出清单内自动存为 `[0, 1]` 比例）
- `--min-length` / `--max-length`：谱面时长（秒）
- `--sort <date|acc|stars|length|combo|miss>`、`--order <desc|asc>`、`--limit <N>`
- `--star-bucket <步长>` + `--per-bucket-limit <N>`：按星级分档排序截断

产出文件：`data/catalog/manifest.jsonl`、`data/catalog/rejected.jsonl`、`data/catalog/summary.json`。

#### 可选：发布 Windows x64 单文件工具

在本机用 `just catalog` 导出时可跳过此步。若要在另一台 Windows x64 电脑上单独运行清单工具，可执行 `just build-cs-win`，将生成的 `catalog/publish/win-x64/LazerCatalog.exe` 复制过去。目标机需安装 .NET 8 或更高版本的运行时。在该文件所在目录打开 PowerShell，直接调用子命令：

```powershell
.\LazerCatalog.exe stats --min-acc 90
.\LazerCatalog.exe export --out data/catalog --min-acc 90
```

---

### 第 2 步：构建二进制训练数据集（`prepare`）

可选：先抽查清单解码与 Mod 对齐情况（不生成二进制文件）：

```sh
just prepare-inspect data/catalog/manifest.jsonl --limit 50 --show-failures
```

正式构建数据集（输出到 `data/dataset/`）：

```sh
just prepare
```

如需自定义路径或清洗阈值，直接在后面追加参数：

```sh
just prepare data/catalog/manifest.jsonl data/dataset --max-frame-gap-ms 50 --min-map-distance 8
```

> 提示：如果 `manifest.jsonl` 来自另一台机器，且已把 osu!lazer 的 `files/` 目录拷到本机，可追加 `--files-dir /path/to/lazer/files` 按内容哈希兜底定位文件。

运行结束后终端会打印有效段数、Mod 分布与各距离/节奏/夹角桶保留率；详细报告保存在 `data/dataset/meta.json`。建议数据量：
- 验证流程：约 `1 万` 有效段
- 首版训练：`5–10 万` 有效段
- 扩大训练：`50–100 万` 有效段

产出文件：`data/dataset/samples.bin`、`weights.bin`、`sequences.jsonl`、`rejected_scores.jsonl`、`meta.json`。

---

### 第 3 步：训练、评估与导出模型（`trainer`）

#### 方式 A：一条命令跑完训练 + 评估 + 导出（推荐）

```sh
just train-all exp1
```

省略实验名时默认写入 `runs/latest/`。要保留多次实验结果，请使用不同的实验名。`train-all` 已设置 `--run-dir`，无需再传 `--run-dir` 或 `--run-name`。追加的参数只用于训练，如需单独设置评估或导出选项，请用方式 B。

```sh
just train-all exp1 data/dataset --epochs 20 --batch-size 128 --lr 0.001 --num-threads 8
```

#### 方式 B：分步执行（便于调参或单独重跑评估/导出）

```sh
# 1. 开始训练（不传 --run-dir / --run-name 时自动写入 runs/run_<UTC时间戳>/）
just train data/dataset --run-name exp1 --epochs 20 --batch-size 128 --lr 0.001

# 2. 在验证集（未参与训练的谱面）上对比人类回放与模型运动统计
just evaluate runs/exp1 data/dataset

# 3. 导出 FP32 model.bin、特征统计量、版本说明与跨语言对照数据
just export runs/exp1 data/dataset
```

常用训练参数（适用于 `just train` 和 `just train-all`）：
- `--epochs <N>`：最大训练轮数（默认 `20`）
- `--batch-size <N>`：每批连续序列片段数（默认 `128`）
- `--seq-len <N>`：单段连续序列最大长度（默认 `32`）
- `--lr <float>`：Adam 学习率（默认 `0.001`）
- `--val-ratio <float>`：按谱面分组的验证集目标占比（默认 `0.15`）
- `--smoothness-weight <float>`：可选二阶加速度平滑约束权重（默认 `0.0`）
- `--patience <N>`：验证集 NLL 早停容忍轮数（默认 `0`，不早停）
- `--num-threads <N|all>`：控制特征统计和 PyTorch 算子的线程数。默认用全部可用逻辑处理器分块计算特征统计，模型训练沿用 PyTorch 的默认线程数。要让模型也使用全部逻辑处理器，可运行 `just train-all exp1 data/dataset --num-threads all`。比较相同批大小下的 `seg/s` 可以判断增加线程是否加速。
- `--seed <int>`：固定随机种子（默认 `42`）

---

### 预览指定谱面的光标移动

```powershell
just preview exp1 2618287
```

参数依次是 `runs/` 下的训练目录名和单个难度的 Beatmap ID。谱面须已收录在
`data/catalog/manifest.jsonl` 中，且对应的本地 lazer 谱面文件仍可读取。
命令每次从 `runs/exp1/best.pt` 导出预览专用权重到 `runs/exp1/previews/model/`，
再由 Rust 运行 GRU 和 MDN 推理，生成或覆盖 `runs/exp1/previews/2618287.osr`。

用 osu!lazer 打开该文件即可观看。回放使用原速、NoFail、无按键，出现 Miss 属于预期。
物件间移动使用固定种子 42 采样分量均值。滑条按曲线跟随，转盘使用圆周运动，
休息后的首跳和不满足训练条件的移动使用平滑插值。预览不读取原始玩家回放。

## 4. 拿到结果：产物说明

运行 `just train-all exp1` 后，所有结果都在 `runs/exp1/` 下：

```text
runs/exp1/
├── config.json              # 本次训练超参数、软硬件版本、参数量
├── split.json               # 严格按 map_key 隔离的训练/验证集划分
├── feature_stats.json       # 仅由训练集有效值计算的 32 维标准化统计量
├── metrics.jsonl            # 每轮训练/验证 NLL、首轮与逐轮吞吐 (seg/s)、分量占比
├── summary.json             # 总耗时、首轮吞吐、最佳轮次与最佳验证 NLL
├── best.pt / last.pt        # PyTorch 最佳验证检查点与末轮检查点
├── eval_report.json         # 验证集分桶运动统计（真实人类 vs neural）
└── export/                  # 【最终交付给 Rust / WASM 预览器的目录】
    ├── model.bin            # 自包含小端 FP32 权重 + 统计量 + CRC32（48,252 字节）
    ├── feature_stats.json   # 特征标准化参数与无效上下文归零规则说明
    ├── model_meta.json      # 格式版本、SHA-256、张量字节偏移、GRU/MDN 公式与自校验误差
    └── reference_io.json    # 匿名连续多步输入/隐藏态/MDN 输出对照样本（供 Rust 对齐验证）
```

> **隐私边界**：`runs/exp1/export/` 内四个文件不包含任何本地文件路径、玩家名、原始谱面或回放标识，可直接复制到预览器仓库使用；格式细节见 [formats.md](formats.md)。

---

## 5. 迭代重跑与常见问题

- **只改模型超参数**（学习率、轮数、平滑权重等）：直接重跑 `just train-all exp2 ...`，无需重跑 `catalog` 和 `prepare`。
- **只改数据清洗阈值**（最小距离、最大缺帧间隔等）：从 `just prepare` 开始重跑，再执行 `just train-all`。
- **改星级 / ACC 筛选范围**：从 `just catalog` 开始重跑。
- **报错 `Beatmap-grouped split requires at least 2 distinct map_keys`**：数据集中有效样本全部来自同一张谱面，扩大 `catalog` 筛选范围以包含至少 2 张不同谱面。
- **训练时希望先测一下吞吐再决定是否扩大数据量**：可先跑 `just train data/dataset --run-name bench --epochs 1`，查看终端输出的 `seg/s` 与 `runs/bench/summary.json` 中的 `epoch1_train_segments_per_sec`。
- **导出阶段自检**：`just export` 会自动用纯 NumPy 按 PyTorch GRU 公式回读刚生成的 `model.bin` 并与 PyTorch 输出逐步比对，若最大误差超过 `1e-5` 会直接中止报错，确保交付权重与布局准确无误。
