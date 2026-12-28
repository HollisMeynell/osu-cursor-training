# osu!standard 拟人光标训练 V2

**状态**　V2-01 至 03 已完成。V2-04 至 06 已实现小批量代码，待本地运行和人工验收，见[运行命令与数据契约](formats.md#v2-小批量数据契约cursor-v21)。独立留出集缺样。V2 尚未训练。当前可运行命令见 [USAGE.md](USAGE.md)，现有二进制契约见 [formats.md](formats.md)。第 7 节保留 V1 的历史记录。

**目标**　只给定谱面和种子，生成一整条有连续速度、自然落点和节奏偏差的光标轨迹。最先检查短滑条提前离开、短折返滑条（跳蛋）少动或停留、连续高强度大跳的过冲与回拉。保留 `just preview exp1 2618287` 的调用形式。预览仍是离线、原速、NF、无按键的单份 `.osr`，不根据分数或命中率选模型。

**核心决定**　物件时间和几何只提供参考。每个时刻只有一个预测光标位置，滑条头、折返、尾点和圆圈都不能把光标强制吸到指定位置。训练和推理共用同一条时间轴。按键只帮助理解真人动作，生成时不看原回放。

## 1. 从 V1 保留什么，为什么要重建样本

| 模块 | 保留 | V2 改动 |
|---|---|---|
| C# `catalog/` | 只读 Realm 快照、目录发现、成绩与文件关联、v1 清单 | 复用本地文件，不改原库。按难度 ID 与 MD5 确认谱面版本 |
| Rust `prepare/` | 谱面解析、Mod 对齐、堆叠、曲线、回放解码和预览写入 | 保留按键边沿和真实时间精度。训练与预览共用连续时间轴、滑条几何及特征提取 |
| Python `trainer/` | uv、CPU PyTorch、按谱面切分、并行统计、批量读取、检查点与导出校验 | 新增 V2 加载器、连续状态训练、整谱闭环评估及独立格式 |
| Rust 预览 | 本地清单定位、固定种子、NF、无按键、回读检查 | 增加 V2 推理。移除正常滑条的强制跟随和每个物件的中心约束，保留 V1 供回归 |

V1 的 `samples.bin` 用真人在物件时刻的两个实际端点建立坐标系，只保存中间 14 点。端点相对圆心的位置没有落盘，滑条内部没有样本。仅从这 28 个数无法唯一恢复原始动作。**V2 必须回到清单所指的原始回放重新提取**，无需重新采集已存在的成绩。

### 1.1 本地基线与证据边界

2026-12-28 的 V1 数据快照来自 `data/dataset/meta.json` 和 `sequences.jsonl`。17,744 条清单记录中有 17,245 条贡献样本。13,113,098 段候选保留 8,472,722 段。2,999,982 段因物件时刻在圆外被拒，1,346,517 段因谱面距离太小被拒，88,264 段因光标位移太小被拒。这些数量不能直接当作可恢复的有效样本数。

3,320,573 条序列平均只有 2.55 段，中位数为 1，52.2% 只有一段。滑条内部和任意拒绝段都会切断隐藏状态。V2 统计连续性时同时报告持续秒数及跨越的物件数，避免采样步长变化制造表面改善。

下表来自 `2618287` 的两份真人 NM 回放与 `exp1` 第 3 轮预览，作为排查样例。该谱已用于设计，后续只做冒烟测试，不充当独立验收证据。

| 指标 | V1 | 真人 A | 真人 B |
|---|---:|---:|---:|
| 73 个连续大跳中间圆，物件时刻距圆心中位数 | 0 px | 17.6 px | 14.7 px |
| 同组圆心最近时刻的绝对偏差中位数 | 0 ms | 14 ms | 13 ms |
| 111 个短单程滑条，结束时距尾点中位数 | 0 px | 74.1 px | 60.9 px |
| 同组滑条，结束时距尾点超过一个圆半径 | 0 | 98 | 92 |

大跳抽查要求相邻三物件均为圆，前后距离均至少 180 px、间隔均不超过 200 ms，最近点搜索窗口为 ±40 ms。短单程滑条时长不超过 180 ms。距离只描述几何，无法单独判断滑条得失。该谱只抽到两个小范围折返，不能据此设定停留率。大跳中过冲也非必然，须从更多谱面估计频率。

## 2. 一条时间轴覆盖圆圈、滑条和下一跳

### 2.1 时间、坐标与数据来源

- 以应用 Mod 和堆叠后的 512 × 384 游戏坐标、真实经过毫秒为统一单位。谱面毫秒除以 `clock_rate` 得真实毫秒。HR 只翻转原谱面几何一次。回放坐标不重复翻转，写回时最后一步才换算为谱面时间并取整。
- 沿用 V1 支持的人工 Standard 组合及排除规则。按 native lazer / legacy、版本、Mod 和帧密度报告覆盖。对已观察到的 `Invalid time` 先保存匿名最小复现，核实具体编码、时间增量和舍入语义，再决定修复或隔离。不可静默跳帧。
- 解码层保留原始时间、坐标、按键位和暂停。对齐层同时产出连续位置和独立按键边沿，合并同时间戳位置时不能吞掉按下或松开。按键匹配含糊时只屏蔽相关辅助标签。
- 时间轴仅依赖谱面。首版在圆圈、滑条头、每次折返、尾点和休息边界放置参考时刻。相邻时刻之间等分到每步最长 64 ms，每步再取 4 个等时子点。保留原始帧用于复核。64 ms 和 4 点是待验证的初值，先量化 32/64 ms 对短折返、急停和过冲峰值的重建误差与数据体积。
- 同时刻事件合并并保留类型与物件索引。重叠物件按时间排序，不能产生负时长或重复预测。每步只监督右端及内部子点，左端继承前步。首步从可复现的初始位置预热，屏蔽预热损失。首个物件前保留足够的接近过程。

### 2.2 轨迹表示与可逆性

对第 i 步使用谱面参考点 `q_i`、有效圆半径 `R`、实际光标 `p_i` 和实际步长 `dt_i`。参考点在圆圈处取堆叠后的圆心，在滑条内按时间和折返取球位，物件间插值。它只用于计算特征与误差。

```text
监督位置    residual_i = (p_i - q_i) / R
恢复位置    p_i = q_i + R * residual_i
跨步速度    v_i = (p_i - p_prev) / dt_i
```

逐子点保存二维残差，首版每步 4 × 2 个位置目标。用固定游戏坐标轴，另输入来跳与去跳方向。禁止除以真人移动距离或头尾距离，这样静止、同位连打和原地折返均可表示。长跳中间偏差可以超过一个半径，不裁到圆内。用真实时间差计算速度，不对零时间差求导。

**重建先于训练**。用真实标签和同一套 Rust 插值还原轨迹，检查采样时刻可逆、跨步不跳变、曲线没有额外极值。用未参与插值的原始帧评估采样损失。若跳蛋静止被参考曲线带动，或大跳峰值明显被平滑，先修改表示再训练。运行时先恢复绝对位置，再在相邻位置间插值，避免把球位运动叠加到静止轨迹上。

### 2.3 连续性和质量控制

| 情况 | 处理 |
|---|---|
| 短滑条、折返、静止、小位移、同位连打、合理偏差、提前离尾 | 留在连续序列中，不重置状态 |
| 点击错位、按键缺失、最近点难以区分、少量稀疏帧 | 分别标注位置、速度、事件、按键的有效性和置信度，按任务降权 |
| 无法可靠插值的大段缺帧、暂停、明显瞬移、持续失控、休息段 | 记录原因并断开，不跨缺口补造动作。新片段重新预热 |
| 转盘 | 首版沿用已有规则运动，显式记录回退区间，前后独立预热。转盘单独统计 |

取消 V1 的准时在圆内、最小谱面距离和最小真实位移硬门槛。检查解码质量与动作可信度时分开计数。对疑似失控、低帧率和边缘越界保存可追溯样例，按训练集分布校准阈值。高强度样本不能单凭速度大或位置偏离较多就被清除。

## 3. 三类行为如何学习和验证

### 3.1 落点和到达时间

主监督始终是带时间的真人轨迹。为普通圆和滑条头提取以下诊断量，必要时作为辅助损失。生成时不再对预测轨迹施加第二次平移或时间偏移。

- 在谱面时刻 `t_obj` 测量光标偏差，再在局部窗口内搜索离圆心最近的 `t_near`。窗口初值为左右各 50 ms，并分别限制在与前后相邻目标的时间中点之内。记录窗口边界命中、平坦驻留和多解标记。
- `arrival_dt = t_near - t_obj`，保留正负号。分别记录进入圆内、最近、速度极小或转向、按下和离开时刻。未进入、长时间停留、重复圆或多次穿越时，缺失与不确定字段单独掩码，不能填零当作精准抵达。
- 分别在 `t_obj` 和 `t_near` 将位置误差投影到来跳方向和垂直方向，除以 R。无稳定方向时保留二维位置，屏蔽方向指标。每个事件只计一次损失，防止重叠窗口重复计权。
- 按键边沿仅供对齐复核和辅助监督。推理不读取真人按键、真人状态、命中结果或下一步真实偏差。最近圆心时刻不等同于实际按键时刻。

### 3.2 短滑条、跳蛋与提前转向

滑条按实际曲线、速度变化、行程数和奇偶方向取样。每步提供当前与未来球位、切线、曲率近似、剩余时长、折返相位、头尾距离、总行程、路径覆盖范围、下个目标方向和时间。距离统一同时考虑 R。仅看头尾距离会把跨度很大的偶数行程误判为原地跳蛋。

| 现象 | 从真人轨迹提取的证据 | 防止误学 |
|---|---|---|
| 正常跟随与切弯 | 光标路程与球路程之比、横向偏差、转向滞后 | 长滑条及大范围折返单独验收，避免模型普遍偷懒 |
| 短滑条提前离开 | 最后一次接近尾部、持续朝下一物件移动的起始时间、尾点时刻误差 | 区分提前转向、从未靠近尾点及中途失控。不能只看尾点误差 |
| 跳蛋停留或少动 | 球位覆盖范围、光标驻留范围、累计路程、按住覆盖率、各折返时的相对距离 | 保留近零位移和轻微漂移。若按键未知，只监督位置，不宣称按住成功 |
| 滑条接大跳 | 离开方向、下一跳距离与可用时间、下一物件落点误差 | 跨尾点保留速度和 GRU 状态，不能强制回尾再起跳 |

首版用连续量描述行为，允许同一滑条先跟随再提前离开。用训练集人工抽样标定停留与提前离开的统计规则，冻结后再跑验证。覆盖范围可用路径采样点的最小包围圆半径估计。单独记录几何覆盖和按键状态，若要声称判定成功，须另行核对对应规则版本。预览本身保持无按键。

### 3.3 连续大跳与惯性

给模型提供前后物件的距离、间隔、转角、CS、预读时间，以及最近若干跳的累计距离、速度需求和连续高强度持续时间。历史运动状态使用上一步实际生成的末位置、速度和前次速度差。坐标变化用真实毫秒换算，避免 DT/HT 和不等步长扭曲速度。

过冲按来跳方向测量。设来跳单位方向为 e，目标圆心为 c，计算 `s(t) = dot(p(t) - c, e) / R`。在目标附近寻找正向峰值、随后沿该轴回撤的幅度和耗时。只有越过目标且出现有效回撤才算过冲回拉。继续同方向去下一物件、侧向切角和未到圆心便折返分开统计。按转角、连续跳数、速度需求和 CS 分桶，观察高强度下的变化，不硬编码每跳都过冲。

## 4. 数据、模型和运行时契约

### 4.1 版本隔离与拆分

- 保留 `data/dataset/`、`runs/exp1/` 和 V1 读取路径。新数据写入 `data/dataset_v2/`，试验使用独立运行名，例如 `runs/v2_pilot/`。V2 不能覆盖 V1 权重、统计量、数据或清单。
- 拟定文件为 `steps.bin`（谱面特征、子点目标、步长和掩码）、`events.jsonl`（事件标签和置信度）、`sequences.jsonl`（成绩、谱面、物件、时间、行范围、断开原因）、`meta.json`（版本、字段、阈值、来源摘要、统计）及拒绝记录。先用小批量实测磁盘与内存，再冻结布局。精确字段、单位、字节序和版本写入 [formats.md](formats.md) 后才全量构建。
- 沿用按谱面分组的原则，同一难度的多条成绩和相同内容的重复记录不跨集合。生成固定的训练、验证和独立留出清单，记录种子及哈希。保留与 V1 可比的谱面子集，独立验收排除已调参、已查看以及 V1 训练用过的谱面。若没有足够的独立谱面，明确报告覆盖缺口。
- 只用训练集有效值拟合标准化、阈值和采样权重。按谱面、玩家和动作类型报告样本集中度，限制大量重复成绩对训练的影响。固定小型回归集覆盖静止、急停、弯道、奇偶折返、短滑条接远跳、连续大跳、暂停及低帧率。

### 4.2 训练路线

1. **先跑确定性基线**。单层 GRU，隐藏维度先试 64。每步输入谱面特征和可递推状态，输出 4 个二维位置残差。用带掩码的稳健位置损失，先验证速度误差，再考虑加速度约束。记录位置、速度、事件和不同场景的损失，避免长滑条主导总分。
2. **再做闭环训练**。起初可使用真人历史状态，随后逐步换成自身生成的状态并延长连续展开。采用连续块截断反向传播，首试 64 步，按真实时间和跨物件数决定是否扩到 128。相邻块传递并分离隐藏状态，随机取块则读取同一序列的前缀预热。打乱后不得跨成绩继承状态。评估必须从谱面独立生成整曲。
3. **按误差加辅助任务**。优先测试带符号时间偏差、末端速度、滑条提前离开和停留。比较移除各项后的整谱效果。平滑项仅抑制异常尖峰，若真实过冲或急停被压平就降低权重。确认时间和位置偏差从生成轨迹中真实体现，不能只看辅助头输出。
4. **最后处理多样性**。先检查确定性模型是否把不同动作平均掉。再试跨多步共享的低维随机变量或轨迹级混合分量，比较多种子下的自然变化、分量概率、有效分量数和抖动。V1 的 top-1 使用率集中只能提示风险。禁止逐帧独立加噪或为增加方差强行制造误差。
5. **保存可追溯产物**。每次试验记录配置、切分、数据摘要、epoch、损失分项、吞吐、峰值内存、生成耗时和回退次数。分开保存最佳和最新检查点。预览同时标记来源 epoch、模型哈希、谱面 MD5 和种子，训练中生成的预览明确标注为中间结果。

### 4.3 Rust 推理与回放

模型导出独立版本标识，包含输入布局、标准化参数、时序状态、权重、输出解码约定和校验和。Rust 根据版本分派，未知或损坏格式明确报错。将谱面特征和推理状态更新做成可独立复用的 Rust 模块，Python 只参与训练与导出。

```text
本地谱面 → 统一几何与时间轴 → 谱面特征 + 上一步生成状态
        → GRU → 绝对位置序列 → 连续插值 → 无按键 NF .osr
```

- 预览接口保持 `just preview <run_name> <beatmap_id>`，目标文件为 `runs/<run_name>/previews/<beatmap_id>.osr`。默认刷新所选运行的最佳检查点，打印实际 epoch。Rust 推理只需已导出的权重、谱面和定位信息，不依赖训练集或原始回放。
- 先比较 Python 与 Rust 的原始特征、掩码、标准化、单步与多步隐藏状态、残差和绝对位置。固定输入下 FP32 初始容差为 `1e-5`，闭环长序列另报漂移。随机版本增加相同种子与随机数流校验。
- 约 4 ms 输出一帧，参考时刻可加帧但不改位置。检查时间单调、首尾覆盖、有限坐标、键值全零、NF、MD5 和独立回读。计数值异常、规则回退和位置修正次数。普通滑条不得静默退回全程贴球。跨仓库 WASM 接入延后至本地预览验收通过。

## 5. 如何判断 V2 可以替代 V1

把真人、V1、V2 放在相同谱面和时间窗口上离线统计，无需增加面向用户的对比命令。V1 不具备的按键指标只用于解释真人。优先比较整条生成轨迹，单步损失用于定位问题。

| 验收组 | 必报指标 | 需要排除的假改善 |
|---|---|---|
| 落点与节奏 | 前后与横向偏差、带符号及绝对到达偏差、圆外率、无有效最近点比例 | 随机偏移、整体时间平移、删除困难样本 |
| 短滑条接跳 | 提前离开率与提前量、尾点偏差、下一跳误差和方向 | 提前离开却没有衔接下一跳 |
| 跳蛋与长滑条 | 停留率、路程比、驻留半径、折返及长滑条跟随误差 | 所有滑条都不动，或停在离球过远的位置 |
| 连续大跳 | 过冲回拉率、峰值、回拉耗时、欠冲率、转向速度、连续误差相关性 | 给每跳添加同幅度过冲或高频抖动 |
| 连续性与运行成本 | 物件边界速度差、异常加速度、漂移、断段与回退率、CPU 整谱耗时、模型大小 | 依靠强制吸附、裁剪或大量规则回退维持稳定 |

**判定流程**

1. 在训练和验证集上为各组预先选定主指标、分桶边界、最小样本数及容许退化量，写入评估配置并冻结。比例比较绝对差，连续量比较 P10/P50/P90 与真人分位数的距离。按谱面等权汇总，报告各桶样本数与按谱面重采样的置信区间。
2. 用同谱多份真人回放估计自然波动。短滑条、跳蛋、落点节奏和连续大跳各组均需比 V1 更接近真人，或已处于真人波动范围。长滑条、一般跳跃和连续性不得超出预定退化量。稀有桶证据不足则标为待补样，不能用总体均值代替。
3. 在冻结的独立留出集上做一次整谱闭环评估，复看典型和最差片段，记录谱面、时间段、种子、模型版本和人工观察。确认无强制回圆心、滑条尾急拉、规律折返、帧间抖动和长期漂移。只在文件检查与实际 lazer 播放均通过后宣布预览验收完成。

## 6. V2 任务清单

按编号推进。每项完成时勾选并补记输入规模、版本、产物、验证结果与遗留风险。标为试验的项目允许记录无收益并停止，不将其自动并入正式模型。

| 状态 | ID | 依赖 | 工作与完成条件 |
|---|---|---|---|
| [x] | V1-BASE | — | C# 清单、Rust 解析对齐、V1 数据与训练、Rust 推理和 NF 写入已存在。提交 `24380d6` 可作为预览基线。此项不代表 V2 已实施 |
| [x] | V2-01 | V1-BASE | 审计原始回放。输出分版本解析成功率、无效时间最小复现、帧间隔和按键边沿统计。分别验证 NM、HR、DT/HT 及 native / legacy。标明修复或隔离范围 |
| [x] | V2-02 | 01 | 固定谱面切分、人工抽查清单和 V1 基线。记录三类重点行为的可用谱面数、真人重复回放数和覆盖缺口，确定数据预算 |
| [x] | V2-03 | 01–02 | 实现 Rust 连续时间轴与几何。用静止、同位、折返、重叠、变速、暂停测试验证时间顺序、零位移可逆、训练与推理特征一致 |
| 代码完成，待验收 | V2-04 | 03 | 提取事件、滑条和过冲标签及掩码。抽查正反例，记录模糊率。确认跳蛋、提前离尾和点击失误不会自动切断有效轨迹 |
| 代码完成，待验收 | V2-05 | 03–04 | 用真人标签重建小批回放。比较不同采样步长与插值方式的误差、峰值保留率、文件体积和吞吐，选择首版布局。若行为在重建时消失，返回 03 |
| 代码完成，待验收 | V2-06 | 05 | 在 `formats.md` 固定 V2 数据契约，实现 Rust 写入、Python 加载与掩码。检查行范围、哈希、拆分隔离、有效样本统计和单/多线程结果一致 |
| [ ] | V2-07 | 06 | 小批量过拟合与确定性 GRU 试训。验证预热、截断反向传播、状态继承和屏蔽损失。输出整谱闭环与使用真人历史输入时的误差差距 |
| [ ] | V2-08 | 07 | 实现第 5 节分组评估，冻结验收配置。根据误差试验辅助任务和相关随机性，提交消融结果，确定正式模型结构 |
| [ ] | V2-09 | 08 | 固定 V2 权重与状态契约，导出连续参考序列。Rust 通过逐步校验、长序列漂移检查、重置与固定种子测试，V1 预览仍能运行 |
| [ ] | V2-10 | 09 | 在独立目录构建全量 V2 数据集并完成训练。根据验证集表现选择最佳检查点，分别保存 `best.pt` 和 `last.pt`，记录训练配置、数据覆盖、各轮损失与资源消耗 |

**下一次开工范围**　先运行 [V2 小批量命令](formats.md#v2-小批量数据契约cursor-v21)，按以下清单验收。当前未编译、未跑测试或构建试验数据。独立验收前仍需补充未参与开发的谱面。

- [ ] V2-04　记录 arrival 和 press 屏蔽率，按成绩及物件索引抽查静止与移动、提前离尾与未靠近、过冲与继续前进。检查误点和这些行为前后的序列是否连续。
- [ ] V2-05　对照完整支撑和留出帧报告，记录误差、峰值保留率、字节和吞吐。64 ms 线性插值暂为默认候选，待实测决定是否调整。
- [ ] V2-06　运行单线程和多线程构建及 Python 对比，记录有效步数、事件数、范围、哈希和拆分检查结果。通过后进入 V2-07。

### 6.1 第 2.1、2.2 节执行记录（2026-12-28）

在仓库根目录运行以下命令。输出仅含聚合统计，按清单格式、回放头版本和 Mod 组合列出解析成功率、对齐数、失败原因、真实帧间隔、帧密度和按键位变化。可用 `--limit` 限制清单行数，`--reconstruct 0` 只审计输入。

```powershell
cargo run --release --manifest-path prepare/Cargo.toml -- audit-v2 --reconstruct 512 > data/audit-v2-final.json
```

- **V2-01**　使用 `rosu-replay 0.3.0`、`rosu-map 0.2.2` 和 v1 清单（SHA-256 `855cf223cf745a7443fbd006f33eaeb8551cc3628954b75a83378b4fa092cea1`）。17,744 条中解码 17,448 条，lazer 为 2,651/2,947，legacy 为 14,797/14,797。严格检查后对齐 16,258 条。无 Mod 2,285 条，含 HR、DT、HT 分别 268、683、18 条，组合可重叠。HT 的成功样例均来自 legacy。
- **时间异常**　`prepare/src/decode.rs` 的匿名复现为血条字符串 `4803.72|1,`。295 份 `30000019` 回放的 LZMA 帧流时间增量均为十进制整数。异常发生在血条绝对时间解析为 i32 时，未对小数取整或改写原件。整份隔离这 295 条、1 条 lazer JSON 错误、994 条倒退或非有限帧记录及 196 条 Mod 拒绝记录。V2 额外检查帧字段数，防止解析库无提示跳帧。
- **采样覆盖**　217,596,910 个合并后位置，54 次暂停。帧间隔按 ≤8、(8,16]、(16,32]、(32,64]、>64 ms 分别有 32,800,606、80,502,334、104,237,397、31,913、8,402 个。按键位从 0 开始，按下 23,012,910 次，松开 23,011,330 次，25,807 对相邻变化同刻。位变化不等同于物件点击，匹配置信度留给 V2-04。
- **V2-03**　`prepare/src/alignment.rs` 保留堆叠后的滑条起点和 HR 处理后的相对曲线。`trajectory.rs` 只从谱面构造时钟，同刻保留所有事件，重叠时优先最近开始的活动物件。首步从 (256,192) 预热并屏蔽损失，每步只产生四个右侧子点。固定坐标轴的 FP32 残差还原为绝对坐标后分段线性插值，跨步共用端点，坐标分量不会产生额外极值。测试覆盖变速、HR、静止、同位、折返、重叠、暂停、同刻按键和训练/推理参考点一致性。

**重建试验**　`prepare/src/audit.rs` 取清单中前 512 份对齐成功的回放。合并同刻位置后每五帧留出第三帧，用其余帧拟合。暂停、休息、预热和超过 64 ms 的插值空隙不计入。表中为位置欧氏误差，体积只计算每步 8 个 FP32 标签。

| 指标 | 32 ms | 64 ms |
|---|---:|---:|
| 有效步数 | 3,485,960 | 1,931,604 |
| 标签字节 | 111,550,720 | 61,811,328 |
| 采样点最大往返误差（px） | 0.000031 | 0.000033 |
| 留出帧数 | 1,326,203 | 1,325,885 |
| 留出帧平均误差（px） | 2.009 | 2.020 |
| ≤180 ms 短折返（5,673 帧） | 0.924 | 0.931 |
| 急停（11,268 帧） | 2.741 | 2.709 |
| 过冲峰值（9,683 帧） | 3.019 | 3.060 |
| 峰值沿来跳方向的平均正向损失（px） | 2.569 | 2.607 |

急停初筛取相邻速度从 ≥1 降至 ≤0.2 px/ms。过冲初筛取 ≥180 px 来跳、物件前后 50 ms 内越过中心且投影速度由正转负的帧。两组均为诊断候选。64 ms 标签少约 45%，暂保留为默认候选。两组留出帧最大误差均达 148.54 px，仍需排查异常片段。留帧本身也会平滑峰值，不能据此冻结布局或判定模型通过验收。

### 6.2 V2-02 固定切分、人工抽查清单与 V1 基线（2026-12-28）

使用第 6.1 节相同的清单、解析器和对齐规则，先以难度 ID 或相同谱面 MD5 做传递合并，再分配整组。保留 V1 训练和验证归属，冲突时训练优先。排除 V1 训练、用于选检查点的验证谱面、已有预览和第 6.1 节前 512 份重建回放涉及的谱面后，**独立留出为 0**。已写出空清单。当前数据只能用于开发和同谱对比，不能用于最终独立验收。补采时另建版本并检查新谱与已用 ID、内容均无交集。

| 集合 | 谱面组 | 可用回放 | 每谱最多 3 份后的预算 | 首批回放 |
|---|---:|---:|---:|---:|
| 训练 | 4,646 | 13,697 | 8,367 | 128 |
| 验证 | 867 | 2,561 | 1,548 | 32 |
| 独立留出 | 0 | 0 | 0 | 0 |

种子 42，按带种子的 SHA-256 排序，同谱优先不同玩家。预算内训练约 432.18 小时、验证约 79.97 小时，按首尾物件跨度估算，包含休息。训练集最大单谱从 65 份减至 3 份，但单一玩家仍占 6,656/8,367 份，不宜把重复回放视为独立玩家。首批训练包含全部抽查窗口对应的成绩。

| 场景候选 | 可用谱面组 | 可用回放 | 有重复的谱面组 | 重复组内回放（含首份） | 多玩家谱面组 |
|---|---:|---:|---:|---:|---:|
| 短单程滑条接下一物件 | 5,285 | 15,499 | 2,563 | 12,621 | 435 |
| 小范围短折返 | 3,008 | 8,725 | 1,425 | 7,072 | 242 |
| 连续大跳 | 3,821 | 11,691 | 1,958 | 9,731 | 287 |

以上取全部 16,258 份对齐回放，重复要求相同 MD5、时钟速率和 HR 状态，且各自有该类窗口。短滑条和小范围折返时长均 ≤180 ms，后者要求多行程、曲线路径包围盒对角线 ≤2R。连续大跳采用第 1.1 节三圆规则。窗口必须有前后帧覆盖且不跨暂停、休息或 >64 ms 缺口。此处只统计候选覆盖，未认定真人提前离尾、停留或过冲。

**抽查与基线**　`data/dataset_v2/frozen/review.json` 从训练预算中选 22 个不同谱面的 NM 窗口，记录成绩、谱面、MD5、真实时间和谱面时间。三类重点场景以及静止、急停、弯道、奇偶折返、短滑条接远跳、暂停和局部低帧率各 2 例。低帧率初筛取相邻两段合计 ≥80 ms。人工复看时可向两侧扩展 250 ms。清单已生成，未作人工行为判定。

V1 固定为提交 `24380d6` 的 `exp1/previews/model` 第 3 轮，验证集加权 NLL 为 −50.988945，模型 SHA-256 为 `d5242a05abfeb96f7e8752f58db6342339146e164957cff3acadcd17ecee37a3`。已在 `frozen/v1/` 保存模型、参考输入输出、配置、切分和 2618287 原始预览。另生成 22 份同谱预览并回读检查 MD5、NF、无按键、有限坐标、时间递增及窗口覆盖。帧流哈希排除文件头生成时间。

**重现**　仓库根目录执行。首行仅用于首次生成，已有完整索引时从第二行开始。冻结脚本拒绝覆盖内容变化的文件。新批次应使用独立目录。

```powershell
if (!(Test-Path data/dataset_v2/inventory.jsonl)) {
    New-Item -ItemType Directory -Force data/dataset_v2 | Out-Null
    cargo run --release --manifest-path prepare/Cargo.toml -- audit-v2 --reconstruct 0 --inventory data/dataset_v2/inventory.jsonl > data/dataset_v2/coverage.json
}
uv run --project trainer --locked python trainer/freeze_v2.py
uv run --project trainer --locked python trainer/verify_v1_review.py
```

`frozen/summary.json` 记录各清单及 V1 文件哈希、分组统计、玩家集中度和数据预算，SHA-256 为 `541bf10e56cfb2ebbba1fb75b287b570575395d236a5416531cd3e5820c4cf75`。`frozen/review_frames.json` 的 SHA-256 为 `21742ed23d68bde5e435e5695611cad5d49c903ded25cdaa27881063f92e90aa`。重复冻结结果一致。9 项 Rust 测试、2 项 Python 测试和 Clippy 均通过。

## 7. V1 执行记录（归档）

以下保留当时的版本、实现细节和测试范围。其中的“待验证”、旧章节编号及路径均属于历史上下文。V1 后续已在本机完成数据集构建和预览回读，最新基线见第 1 节。当前任务以第 6 节为准。

### A1（已完成：独立仓库初始化与官方 `ppy/osu` Realm 方案核对）
- **时间**：2026-12-28
- **所用版本**：
  - .NET SDK `10.0.114` / `8.0.133`（`catalog/LazerCatalog.csproj` 目标框架 `net8.0`，本机运行时 `Microsoft.NETCore.App 8.0.33`）
  - NuGet `Realm 20.1.0`（与官方 `ppy/osu/master` `osu.Game.csproj` 一致）
  - 官方 `ppy/osu` 源码参考：`RealmAccess.cs`（schema v53）、`ScoreInfo.cs`、`BeatmapInfo.cs`、`BeatmapSetInfo.cs`、`BeatmapDifficulty.cs`、`BeatmapMetadata.cs`、`RulesetInfo.cs`、`RealmFile.cs`、`RealmNamedFileUsage.cs`、`RealmUser.cs`、`RealmFileStore.cs`、`ModelExtensions.cs`、`OsuStorage.cs`、`LegacyDatabasedScore.cs`、`LegacyScoreEncoder.cs`、`ppy/osu-framework` `WindowsGameHost.cs`
  - Rust `rustc 1.100.1` / `cargo 1.100.1`（`prepare/Cargo.toml` edition `2024`）
  - `uv 0.13.13`，Python `3.14.10`（`trainer/.python-version` 暂固定为 `3.14`，C1 引入 CPU PyTorch 时按 wheel 兼容性复核）
- **输入规模**：无（项目初始化与源码 Schema 核对；当前 Linux 开发机未安装 osu!lazer，最终执行目标为 Windows 游戏机）
- **产物位置**：
  - 仓库根目录 `/home/spring/code/osu-cursor-traning`（`git init`、`.gitignore`、`README.md`、`docs/NEURAL_TRAINING.md`、`docs/formats.md`）
  - `catalog/`、`prepare/`、`trainer/` 骨架及本地忽略目录 `data/catalog/`、`data/dataset/`、`runs/`
- **验收结果**：
  - 数据目录策略：Windows 自动定位 `%APPDATA%\osu` 并解析 `storage.ini` 中的 `FullPath` 重定向（支持 `--data-dir` 与 `OSU_LAZER_DATA_DIR` 显式覆盖）
  - 安全读取方式：先以共享只读方式将 `client.realm` 复制到临时快照目录，再以 `IsReadOnly = true, IsDynamic = true` 打开并在退出时清理临时目录，对原库及原目录零写入、零迁移、零锁残留
  - 星级口径：读取 `Beatmap.StarRating` 原谱面 Standard 星级（`< 0` 或非有限值记为 `null`，有效值标注 `stars_source = "realm_base_standard"`）
  - 文件关联：严格区分 `Beatmap.Hash`（SHA-256 存储键）与 `Beatmap.MD5Hash`，谱面通过 `BeatmapSet.Files` 匹配 `Beatmap.Hash` 且限定 `.osu`，回放通过 `Score.Files` 匹配 `.osr`，按 `files/{h[0]}/{h[0..2]}/{h}` 映射真实路径
  - `dotnet build catalog/LazerCatalog.csproj`、`cargo check --manifest-path prepare/Cargo.toml`、`uv --directory trainer sync --locked` 均通过

### A2（已完成代码实现、Windows 自动查找与自动化测试；待 Windows 游戏机真实库复核）
- **时间**：2026-12-28
- **所用版本**：
  - `catalog/LazerCatalog.csproj`（`net8.0`，`Realm 20.1.0`，禁用无模型 Fody 警告）
  - `catalog/tests/LazerCatalog.Tests/LazerCatalog.Tests.csproj`（`net8.0`，`xUnit 2.9.2`，`Realm 20.1.0`）
- **输入规模**：
  - 仿真 osu!lazer schema v53 `client.realm` 集成测试数据集（含同曲多难度、同难度多成绩、未提交谱面/未知星级、无回放、缺失谱面链接、Hash 不一致、磁盘缺文件、多 `.osr` 歧义、非 `.osr` 附件、`DeletePending`、非 Standard 成绩、不兼容 Schema 等场景）
- **产物位置**：
  - `catalog/CatalogModels.cs`（数据定位、Mod、有效成绩、拒绝记录、扫描统计与 Schema 信息模型）
  - `catalog/LazerLocator.cs`（Windows `%APPDATA%\osu` + `storage.ini` `FullPath` 自动发现、`%LOCALAPPDATA%` 兜底、`--data-dir` / `OSU_LAZER_DATA_DIR` 覆盖、运行中 `osu!` 进程提示）
  - `catalog/LazerReader.cs`（临时快照只读动态 Realm 读取、Schema 校验、Standard 成绩查询、谱面 `.osu` 与回放 `.osr` 路径解析及可读性校验、`.osr` 头版本识别 `lazer_osr`/`legacy_osr`/`unknown`、`Mods`/`Statistics` JSON 解析、`SynchronizationContext` 隔离）
  - `catalog/Program.cs`（`locate` 与 `inspect` CLI 子命令，内置同曲多难度 / 同难度多成绩 / 无回放三类 A2 抽查视图）
  - `catalog/tests/LazerCatalog.Tests/`（`LazerLocatorTests.cs`、`LazerReaderTests.cs`、`TestOsuSchema.cs`）
- **验收结果**：
  - `dotnet test catalog/tests/LazerCatalog.Tests/LazerCatalog.Tests.csproj` 全部通过（8/8 通过，0 警告，0 错误），验证：
    - 读取前后原 `client.realm` SHA-256、修改时间及数据目录文件列表完全不变
    - Windows `storage.ini` `FullPath` 重定向与 `--data-dir` 显式路径（目录或 `client.realm`）解析正确
    - 同曲多难度（如 `Insane` / `Extra`）分别精确对应各自 `.osu` 存储路径；同难度多成绩共享 `.osu` 路径并分别对应各自 `.osr` 回放路径；自定义 Mod 参数（如 `DT` `speed_change: 1.25`）与 `Miss` 计数完整保留
    - 无回放（`no_replay_file`）、缺谱面链接（`missing_beatmap_link`）、Hash 不一致（`beatmap_hash_mismatch`）、磁盘缺文件（`replay_file_missing` / `beatmap_file_missing`）、多 `.osr` 歧义（`ambiguous_replay_files`）、非 `.osr` 条目（`no_osr_replay_entry`）、已删除谱面集（`beatmap_set_delete_pending`）及不兼容 Schema 均准确归类或报错
  - `dotnet build catalog/LazerCatalog.csproj -c Release -r win-x64 --no-self-contained` 通过（0 警告，0 错误），生成 `LazerCatalog.exe` 与 `realm-wrappers.dll`
  - 待在 Windows 游戏机实机执行：`dotnet run --project catalog -- locate` 与 `dotnet run --project catalog -- inspect --show-rejected` 进行真实数据抽查确认

### A3（已完成筛选、统计、JSONL 导出与 Windows 交叉编译；待 Windows 游戏机实机导出首批清单）
- **时间**：2026-12-28
- **所用版本**：
  - `catalog/LazerCatalog.csproj`（`net8.0`，`Realm 20.1.0`，`RollForward=Major`）
  - `just 1.59.0`（仓库根目录 [Justfile](file:///home/spring/code/osu-cursor-traning/Justfile) `build-cs-win`）
- **输入规模**：无（按要求跳过测试、仅完成编译打包；待在 Windows 游戏机上直接运行 `LazerCatalog.exe` 生成首批 `data/catalog/` 清单）
- **产物位置**：
  - `catalog/CatalogModels.cs`、`catalog/LazerReader.cs`（补充读取 `Beatmap.Length` -> `length_ms`）
  - `catalog/ScoreFilter.cs`（`stats` / `list` / `export` 共用筛选与采样逻辑：支持 `--min-stars`/`--max-stars`、`--min-acc`/`--max-acc`、`--min-length`/`--max-length` 秒级时长；支持 `--sort date|acc|stars|length|combo|miss`、`--order desc|asc`、`--limit` 全局截断，以及 `--star-bucket <步长>` + `--per-bucket-limit <N>` 按星级分档排序抽样，如每 `0.5*` 一档各取 `acc` 前 2000；含边界未四舍五入比较，星级或时长缺失在启用对应条件时单独统计并排除）
  - `catalog/ManifestWriter.cs`（输出 UTF-8 无 BOM 的 `manifest.jsonl`、`rejected.jsonl` 与可核对统计 `summary.json`（含排序、截断与各星级分档计数），字段遵循 `docs/formats.md` v1 并包含 `length_ms`）
  - `catalog/Program.cs`（接入 `stats`、`list`、`export` 子命令，保留 `locate`、`inspect`）
  - `Justfile`（新增 `build-cs-win` 交叉编译任务）
  - `catalog/publish/win-x64/LazerCatalog.exe`（5.0 MB 单文件 Windows x64 可执行程序，已忽略于 `.gitignore`）
- **验收结果**：
  - `just build-cs-win` 编译与单文件发布通过（0 警告，0 错误），输出 PE32+ x86-64 `LazerCatalog.exe`
  - 待在 Windows 游戏机实机执行 `LazerCatalog.exe stats` / `list` / `export` 核对数量并交付首批 `data/catalog/manifest.jsonl` 与 `rejected.jsonl`

### B1（已完成代码实现与 clippy 检查；待接入首批真实清单实机核对）
- **时间**：2026-12-28
- **所用版本**：
  - Rust `rustc 1.100.1` / `cargo 1.100.1` / `clippy 0.1.100`（`prepare/Cargo.toml` edition `2024`）
  - 锁定解析库：`rosu-map = "=0.2.2"`、`rosu-replay = "=0.3.0"`（以及 `clap 4.6.10`、`serde 1.0.230`、`serde_json 1.0.157`、`md-5 0.10.6`、`sha2 0.10.9`，锁定于 `prepare/Cargo.lock`）
  - 核对源码确认 `rosu-replay 0.3.0` 同时支持 legacy `.osr` 与 osu!lazer `.osr`（`game_version >= 30_000_000`，`>= 30_000_001` 解析 LZMA 压缩的 `LazerScoreInfo` JSON 含 `mods` 与 `pauses`）
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查，不运行编译测试；待 A3 在 Windows 导出真实 `data/catalog/manifest.jsonl` 后抽检）
- **产物位置**：
  - `prepare/Cargo.toml`、`prepare/Cargo.lock`
  - `prepare/src/decode.rs`（`manifest.jsonl` v1 读取与 SHA-256 记录、原路径与 `--files-dir` 哈希路径双解析、`.osu` 字节 MD5 与清单及回放头双重校验、`lazer_osr`/`legacy_osr`/`unknown` 格式核对与按格式分类失败原因、遵循 `LegacyScoreDecoder` 语义的引导帧 `[256,-500]` 清理与时间倒退帧剔除）
  - `prepare/src/main.rs`（`prepare inspect` 诊断子命令，按 `replay_format` 汇总成功/失败原因并展示样本帧范围）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机执行 `prepare inspect --manifest data/catalog/manifest.jsonl --show-failures` 验证真实 NM/lazer/legacy 文件对还原结果

### B2（已完成代码实现与 clippy 检查；待实机样本核对）
- **时间**：2026-12-28
- **所用版本**：同 B1（`rosu-map = "=0.2.2"`、`rosu-replay = "=0.3.0"`）
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/alignment.rs`（清单与回放头/`lazer_score_info` 双重 Mod 校验；支持 `NM`/`HD`/`HR`/`DT`/`NC`/`HT`/`DC` 及中性 Mod `CL`/`NF`/`SD`/`PF`/`SV2`，支持读取自定义 `speed_change` 并校验范围；明确拒绝 `AT`/`CN`/`AP`/`RX`/`TD` 等非人类 Mod 及不支持/冲突 Mod；通过 `TransformProvenance` 显式追踪避免重复翻转或重复变速：HR 仅翻转谱面物件与 `rosu-map` 相对滑条控制点，不二次翻转 `.osr` 光标；移植 osu!standard 新旧版堆叠算法（含滑条尾负堆叠与 `-6.4 * scale` 偏移）；将物件、Break、Pause 与光标帧统一到实际经过毫秒时间轴并计算有效 `circle_radius` 与 `preempt_real_ms`）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机以 `prepare inspect` 对照 NM / HR / DT / HT 真实样本核对方向、堆叠与时间基准

### B3（已完成代码实现与 clippy 检查；待实机抽查）
- **时间**：2026-12-28
- **所用版本**：同 B1
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/segments.rs`（构建物件路点图，滑条内部/转盘/Break/Pause/长休息段自动切断序列且不拼接不相邻好样本；两端按 `<= R` 硬约束及前后最多 `30ms` 且不超相邻间隔 `30%` 窗口计算分段线性精确最近距离 `aim_error`，按 `0.30 / 0.60 / 0.80` 分级并取较差端；检查缺帧间隙、瞬移、越界与稀疏采样降权；保留点击失误但落点合格的片段；按距离、节奏与折返夹角分桶统计保留率）
  - `prepare/src/features.rs`（以谱面 `A -> B` 构建局部正交系，构造 32 维输入特征及特征元数据描述；对 `[t_A, t_B]` 等时 16 点插值并以实测光标端点 `A'`, `B'` 归一化 28 维无裁剪标签；内置可逆坐标还原函数 `reconstruct_target_points`）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机运行 `prepare build` 后抽查急停、折返、缺帧与点击失误样本及端点可逆性

### B4（已完成代码实现与 clippy 检查；待实机生成首批 ~1 万段数据集）
- **时间**：2026-12-28
- **所用版本**：同 B1
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/dataset.rs`（流式写出无头小端 FP32 `samples.bin` `[N,60]` 与 `weights.bin` `[N]`、`sequences.jsonl`（含 `score_id`, `map_key`, `start_row`, `length`, `first_object_index`）、`rejected_scores.jsonl` 与完整 `meta.json`（含格式/特征版本、32 维字段连续/二值标注、清洗阈值、来源清单 SHA-256、解析器版本、按回放格式与 Mod 统计、序列长度分位数及分距离/节奏/夹角保留率），落盘后强制校验 `240*N` 与 `4*N` 字节长度一致）
  - `prepare/src/main.rs`（`prepare build` CLI 子命令与终端质量报告输出）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机以真实清单运行 `prepare build --manifest data/catalog/manifest.jsonl --out data/dataset` 累计约 1 万有效段并核对质量报告

### C1（已完成 `uv` 环境锁定与数据加载/分组/标准化/掩码代码；待真实数据集验证）
- **时间**：2026-12-28
- **所用版本**：
  - `uv 0.13.13`，Python `3.14.10`（`trainer/.python-version` 固定 `3.14`）
  - 锁定依赖（`trainer/uv.lock`）：`torch==2.16.0+cpu`（Linux/Windows 显式指向 `https://download.pytorch.org/whl/cpu`）、`numpy==2.5.5`
- **输入规模**：无（按要求仅完成代码编写与依赖锁定，暂不做真实数据验证）
- **产物位置**：
  - `trainer/pyproject.toml`、`trainer/uv.lock`、`trainer/.python-version`
  - `trainer/dataset.py`（`PreparedDataset` 基于 NumPy `memmap` 校验 v1 `meta.json`、`240*N` 字节 `samples.bin`、`4*N` 字节 `weights.bin` 及 `sequences.jsonl` 无重叠全覆盖；`split_by_map_key` 严格按 `map_key` 分组划分并断言零重叠、支持 `split.json` 持久化；`FeatureStandardizer` 基于 float64 Chan 并行方差累计仅统计训练集有效值，二值字段不标准化、极小标准差特征保持 `std=1.0`、变换后无效上下文段强制全 0；`SequenceChunkDataset` 与 `collate_sequence_batch` 保持序列内部顺序并对短序列右补齐生成 `mask`）
  - `Justfile`（新增 `trainer-sync` 配方）
- **验收结果**：
  - `uv --directory trainer sync --locked` 与 `uv run --project trainer --locked python -m py_compile ...` 通过
  - 待 B4 生成真实 `data/dataset/` 后验证谱面分组划分与训练集统计量

### C2（已完成 GRU + MDN 模型、CPU 训练脚本与 `Justfile` 训练配方；待真实数据试训）
- **时间**：2026-12-28
- **所用版本**：同 C1（`torch==2.16.0+cpu`、`numpy==2.5.5`）
- **输入规模**：无（按要求仅完成代码编写，暂未执行试训）
- **产物位置**：
  - `trainer/model.py`（单层 `GRU(32, 32) -> Linear(32, 171)` 共 `11,979` 参数 / `46.79 KiB` FP32；MDN 输出布局 `3 x [logit, mean[28], raw_scale[28]]`，`scale = softplus(raw_scale) + scale_eps`；按分量先求和 28 维对角高斯对数密度再 `logsumexp` 的加权掩码 NLL 损失，支持可选速度连续性平滑项；内置线性轨迹微拱偏置初始化与单步推理接口 `step()`）
  - `trainer/train.py`（默认超参数 `seq_len=32, batch_size=128, lr=1e-3, epochs=20`，强制 CPU 执行；每轮校验有限损失并记录首轮与逐轮 `segments/sec` 吞吐及分量使用率；写出 `config.json`、`split.json`、`feature_stats.json`、`metrics.jsonl`、`best.pt`、`last.pt` 与 `summary.json`）
  - `Justfile`（新增 `train` 与 `train-all` 配方，均通过 `uv run --project trainer --locked` 执行）
- **验收结果**：
  - 静态编译、模块导入与参数量校验通过（`11,979` 参数与设计一致），CLI `--help` 正常
  - 待真实 5-10 万段数据集就绪后执行 `just train` 记录首轮吞吐并保存最佳验证检查点

### C3（已完成运动统计评估、FP32 导出器与格式规范定稿；待训练完成后实机导出）
- **时间**：2026-12-28
- **所用版本**：同 C1（`torch==2.16.0+cpu`、`numpy==2.5.5`）
- **输入规模**：无（按要求仅完成代码编写，待 C2 产出 `best.pt` 后实机执行）
- **产物位置**：
  - `trainer/evaluate.py`（严格加载 `split.json` 验证集整段连续序列推理，无分块断隐藏状态；对比真实人类回放与 `neural` 预测的峰速时刻、最大横向偏移占比、起步迟滞、末端停顿、过冲/回拉、加速度与段间速度变化；按距离、夹角、速度、CS 分桶，并单列 `<20°` 折返与 `>=2R` 普通跳跃偏移检查，输出 `eval_report.json`）
  - `trainer/export.py`（导出自包含小端二进制 `model.bin`（`OSUCM001` v1，48B 文件头 + CRC32 + 标准化统计量 + 11,979 个 FP32 权重，总计 `48,252` 字节）、`feature_stats.json`、`model_meta.json` 及连续多步 `reference_io.json`；导出时自动以纯 NumPy 按 PyTorch `reset, update, new` 双偏置公式回读 `model.bin` 与 PyTorch 输出逐步对齐核验 `max_abs_diff <= 1e-5`；产物中不含任何本地路径、玩家信息或原始谱面/回放标识）
  - `docs/formats.md`（定稿第 3 节 `model.bin` v1 文件头、精确字节偏移表与 Rust/WASM 推理数学契约）
  - `Justfile`（新增 `evaluate` 与 `export` 配方）
- **验收结果**：
  - 静态编译、模块导入与 CLI `--help` 正常
  - 待 C2 训练产出检查点后运行 `just evaluate runs/<run>` 与 `just export runs/<run>` 交付实机评估报告与模型产物
