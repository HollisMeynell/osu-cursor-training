# 光标轨迹模型使用指南

已有训练结果时，优先保留 `runs/exp1/best.pt`。它是 PyTorch 检查点，权重保存在 `checkpoint["model"]` 中。调整预览的随机强度或噪声相关时间无需重新训练。

以下命令均在仓库根目录执行。将 `exp1` 换成你的训练目录名，将 `4395907` 换成本地已收录的谱面 ID。

## 直接生成回放

确保已安装项目使用的 just、uv 和 Rust 工具链，且 `data/catalog/manifest.jsonl` 中记录的谱面文件仍可读取。预览不需要原始玩家回放或训练集。

```powershell
# 只用模型均值，作为对照
just preview exp1 4395907 --temperature 0

# 加入少量低频相关噪声
just preview exp1 4395907 --temperature 0.2 --noise-ms 100
```

每次预览都会从 `best.pt` 重新导出模型到 `runs/exp1/previews/model/`，然后生成只包含光标移动的 NoFail 回放 `runs/exp1/previews/4395907.osr`。**同一谱面的下一次预览会覆盖上一次回放**，需要对比时请先另存。预览不会改写权重。

### 调整随机性

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--temperature` | `0` | 非负数。设为 0 时完全关闭采样。值越大，随机偏移幅度越大。 |
| `--noise-ms` | `100` | 正数，单位为毫秒。值越大，随机偏移保持相关的时间越长。仅在开启采样时生效。 |

参数按 **命令行显式指定 → 检查点中的 sampling → 默认值** 的顺序逐项取值。旧版 `exp1` 若没有采样配置，直接执行 `just preview exp1 4395907` 就会使用均值。

如果整体走向满意但有高频抖动，先用均值作对照，再固定 `--temperature 0.2`，分别尝试 `--noise-ms 100` 和 `150`。相关时间只影响随机偏移，无法消除均值轨迹本身的突变。

## 选择和保存模型

| 文件 | 用途 |
| --- | --- |
| `runs/exp1/best.pt` | 验证损失最低的一轮。预览、评估、导出默认都读取它。 |
| `runs/exp1/last.pt` | 最近完成的一轮。与最佳轮次可能不同。 |
| `runs/exp1/config.json` | 训练参数，便于复现实验。 |
| `runs/exp1/metrics.jsonl` | 每轮的训练和验证损失。 |

检查点还包含架构标识、轮次、验证损失、训练集和验证集元数据。新版额外保存采样参数。文件没有保存优化器状态，无法仅凭它精确恢复中断时的训练进度。

要在另一份兼容的项目中预览，将检查点放到 `runs/<名称>/best.pt`，并准备好当地的谱面目录清单。若想对比最后一轮，可将 `last.pt` 复制为 `runs/exp1-last/best.pt`，再执行 `just preview exp1-last 4395907`，保留原来的最佳权重。

## 在 Python 中加载

在仓库根目录使用 trainer 的 Python 环境。以下示例读取检查点并查看轮次，不需要加载数据集。

```python
import sys
from pathlib import Path

sys.path.insert(0, "trainer")
from model import load_best

net, checkpoint = load_best(Path("runs/exp1"))
print(checkpoint["epoch"], checkpoint["validation"])
print(checkpoint.get("sampling", {}))
```

`load_best` 使用项目中的 `ResidualTrajectoryModel` 构建网络、加载权重并切换到评估模式。模型接收已编码的谱面特征，不能直接传入 `.osu` 文件。

若已有与 `DatasetV2` 一致的单条序列 `item`，可以继续执行：

```python
import torch

x = torch.tensor(item["features"], dtype=torch.float32)[None]
mean_path = net.generate(x)
sample_path = net.generate(x, seed=42, temperature=0.2, noise_ms=100)
```

输入形状为 `[批量, 步数, 27]`，输出为 `[批量, 步数, 4, 2]`，每步包含四个按时间排列的绝对坐标点。直接调用 `generate` 默认使用均值，采样参数需显式传入。

## 导出和评估

```powershell
just export runs/exp1
just evaluate runs/exp1
```

这里传入完整训练目录路径。导出结果位于 `runs/exp1/export/`，与预览使用的导出目录分开。

- `model.bin` 包含二进制文件头和 FP32 权重。Rust 端按约定的网络结构和张量顺序加载。
- `model_meta.json` 包含采样配置、步长、轮次、张量形状和校验信息。使用仓库的 Rust 预览实现时，与 `model.bin` 一起保留。
- `feature_stats.json` 记录输入归一化参数。
- `reference_io.json` 提供核对推理实现的样例输入和网络原始输出。

评估需要与检查点匹配的验证数据，默认写入 `runs/exp1/eval_report.json`。报告主要衡量位置偏差，不能单独判断高频抖动。若要与预览使用同一组参数，可执行：

```powershell
just evaluate runs/exp1 data/dataset --temperature 0.2 --noise-ms 100
```

Python 与 Rust 的随机数生成器不同，开启采样后相同种子也不保证逐点一致。
