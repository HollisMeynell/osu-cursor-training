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

每次预览都会从 `best.pt` 重新导出模型到 `runs/exp1/previews/model/`，然后生成附带交替按键的 NoFail 回放 `runs/exp1/previews/4395907.osr`。**同一谱面的下一次预览会覆盖上一次回放**，需要对比时请先另存。预览不会改写权重。

### 调整随机性

当前 cursor-bi-v3 推理优先使用命令行参数，其次读取检查点的 sampling，最后使用下表默认值。exp4-epoch2 保存的温度是 0.15，建议先显式指定 `--temperature 0` 查看回放。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--temperature` | 0 | 控制轨迹噪声和模式采样。设为 0 时选择最高分模式并关闭轨迹噪声。 |
| `--mode-strength` | 0 | 与温度相乘得到模式采样温度。为 0 时每段选最高分模式。 |
| `--landing-temperature` | 跟随 temperature | 单独控制落点采样。与轨迹温度均为 0 时关闭采样。 |
| `--landing-strength` | 1 | 与落点温度相乘控制落点随机偏移。设为 0 仍保留均值修正。 |
| `--noise-ms` | 80 | 控制轨迹噪声及连续落点偏移的相关时间，单位为毫秒。 |

在 exp4-epoch2 上可以只打开落点采样，让相邻点击共享部分偏移，移动过程不再额外叠加随机噪声。

```powershell
just preview-osu exp4-epoch2 runs/exp3/test.osu --temperature 0 --landing-temperature 1 --noise-ms 200
```

关闭落点采样时，均值偏移限制在 0.8 倍圆半径内。开启后，按模型预测的协方差采样，并用 0.45 倍圆半径的高斯先验抑制过大偏差。超过 0.7 倍圆半径的部分逐渐压缩，接近 1.08 倍圆半径时饱和，允许少量出圈。回放的实际偏差还受堆叠坐标和取整影响。预览使用固定种子，重复运行同一配置可复现。

### 运动修正

预览在开场、休息或转盘结束后，从上一帧的实际位置过渡到模型轨迹，最长 160ms，最迟在第一次点击时完成。Python 评估没有前段回放位置，因此不模拟这段过渡。

- 模式切换时，只抵消两种预测在交界处造成的速度突变，修正量在 48ms 内衰减。
- 小范围折返滑条按中段实际绕行距离决定是否加强平滑。大范围滑条对偏离参考轨迹较远的部分做渐进修正，并在出滑后平滑释放。
- 连续点击之间的普通跳跃沿原轨迹重新分配时间。已经减速的端点、短距离快串和极高速跳跃会减小调整幅度。跳跃重定时跳过同位置连点和包含滑条的区间。

以上调整只作用于生成阶段，已有权重可以直接使用。比较回放时应同时检查点击时刻、滑条中段和出滑速度。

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
