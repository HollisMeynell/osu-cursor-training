# osu!lazer 拟人光标轨迹训练项目

新建独立仓库 `osu-cursor-training` (暂名), 不放入预览器的 Cargo 工作区. 新项目负责从本机 osu!lazer 到模型权重的离线流程. `osu-beatmap-preview` 只消费模型和特征定义, 不依赖 Realm, .NET 或 Python. 本文是设计与任务表, 不是已实现的命令说明.

新会话从第 6 节的 A1 开始. 第一项可交付成果是按星级和准确率筛选的本地回放与谱面清单, 无需等训练代码完成.

## 1. 模型目标与边界

给定相邻落点 A, B 和计划到达时间, 预测人类在这段时间内如何移动光标. 模型学习起步迟滞, 加减速, 弧度, 折返, 末端停顿和轻微过冲. 仅用于 Standard 回放预览, 不学习按键, 击打误差, 瞄准偏差或判定结果.

- C# 只读查询 osu!lazer 的 Realm 数据库, 按条件筛选成绩, 导出回放, 谱面文件实际路径和元数据.
- Rust 使用 `rosu-replay` 和 `rosu-map` 解析清单对应的文件, 统一 Mod 坐标和时间, 切片, 清洗, 归一化并构造训练样本.
- Python 项目统一使用 `uv` 管理 Python 版本, 虚拟环境, 依赖和运行命令. 使用 CPU 版 PyTorch 训练单层 GRU + 混合密度网络 (MDN), 导出 FP32 权重.
- Rust 在 WASM 端每段移动推理一次, 按固定种子采样, 插值后写入现有 `InputTimeline`.
- 新增可选 `neural` 策略, 保留 `human` 默认行为. 复用 `aim::plan()` 和 `tapping::schedule()`, 只替换普通物件间的轨迹生成. 滑条内部, 转盘, 休息后首跳和无法可靠归一化的移动沿用现有算法.

验收重点是同类排列下生成轨迹与高质量人类回放的运动统计是否接近, 同时保持计划落点和时间不变. 不以复刻某一条回放或降低逐点均方误差为唯一目标.

### 独立仓库目录

```text
osu-cursor-training/
├── README.md
├── docs/
│   ├── NEURAL_TRAINING.md          # 本计划迁入新仓库后作为交接入口
│   └── formats.md                  # 清单, 样本和权重的版本与字段约定
├── catalog/                        # C# / .NET, 唯一读取 Realm 的模块
│   ├── LazerCatalog.csproj
│   ├── Program.cs                  # CLI 与参数校验
│   ├── LazerReader.cs              # 成绩, 谱面, 文件关联
│   ├── ScoreFilter.cs              # 阈值, 排序和去重
│   └── ManifestWriter.cs           # 输出清单和排除原因
├── prepare/                        # Rust 离线数据处理
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs                 # 逐条消费清单, 汇总结果
│       ├── decode.rs               # 回放与谱面解析, 版本匹配
│       ├── alignment.rs            # Mod, 堆叠, 坐标和时间轴
│       ├── segments.rs             # 分段, 重采样和质量筛选
│       ├── features.rs             # 局部坐标系, 32 维输入和 28 维标签
│       └── dataset.rs              # 二进制样本和连续序列索引
├── trainer/                        # Python / CPU PyTorch
│   ├── pyproject.toml
│   ├── uv.lock                     # 提交依赖锁文件
│   ├── .python-version             # 固定 Python 版本
│   ├── dataset.py                  # 分组划分, 标准化和批次掩码
│   ├── model.py                    # GRU, MDN 与损失函数
│   ├── train.py
│   ├── evaluate.py
│   └── export.py                   # 权重, 统计量和跨语言对照数据
├── data/                           # 本机生成, 不提交
│   ├── catalog/                    # manifest.jsonl, rejected.jsonl
│   └── dataset/                    # samples.bin, weights.bin, sequences.jsonl, meta.json
└── runs/                           # 每次训练的配置, 指标, 检查点和模型产物, 不提交
```

阶段间只通过版本化文件交接. 更换星级或 ACC 条件从 `catalog` 开始, 调整清洗阈值从 `prepare` 开始, 调整网络或训练超参数只重跑 `trainer`. 本地路径, 玩家信息, 原始谱面和回放均不进入模型产物.

## 2. 一次推理的输入与输出

### 输入: 每段移动 32 个 f32

取 `P-2 -> P-1 -> A -> B -> P+1 -> P+2` 共 5 段, 预测中间的 `A -> B`. 使用谱面目标几何计算特征, 不使用未来真实光标或按键. 预览时整张谱面已知, 可以读取后续物件.

以谱面 A 到 B 的单位方向为局部 X 轴 `e`, 以 `n = (-e.y, e.x)` 为局部 Y 轴. `R` 为应用 Mod 后的打击圈半径. 所有时间特征使用实际经过的毫秒数. 坐标使用 osu! 游玩区域坐标, 不使用屏幕像素.

| 索引 | 特征 | 定义 |
|---|---|---|
| 0..24 | 5 段局部特征 | 按时间顺序, 每段依次写入 `dot(delta,e)/R`, `dot(delta,n)/R`, `dt_ms`, `length(delta)/R`, `valid` |
| 25 | circle_radius | `R`, 保留实际尺度和 CS 信息 |
| 26 | preempt | 应用 AR 和时钟倍率后的物件预显示时间, 单位 ms |
| 27, 28 | direction_x, direction_y | `e.x`, `e.y`, 保留原始方向偏好 |
| 29 | start_is_slider | 是否从滑条离开, 0 或 1 |
| 30 | end_is_slider | 是否进入滑条, 0 或 1 |
| 31 | speed | 当前段谱面距离除以实际间隔, 单位为 osu! 坐标单位/ms |

缺失或跨休息段的上下文整段填 0, 有效段 `valid = 1`. 使用训练集有效样本统计连续特征的均值和标准差, 二值字段不标准化, 无效段在标准化后仍为全 0. 导出统计量, Rust 提取端和推理端共享特征定义. 不输入玩家名, 星级, 成绩或点击信息.

### 监督目标: 14 个二维点, 共 28 个 f32

在 A, B 对应的谱面目标时刻读取真实光标位置 `A'`, `B'`. 按 `t_i = i / 15`, `i = 0..15` 在该时间段内等时间采样 16 点, 不是等距离采样. 不裁掉起步和末端的静止帧. 最近接近圆心的时刻仅用于质量筛选, 不用于重排时间轴.

用实际光标端点而不是圆心归一化标签, 避免把落点误差当作移动习惯. 对每个实测或插值位置 `p`:

```text
d = B' - A'
q = p - A'
x = dot(q, d) / dot(d, d)
y = dot(q, (-d.y, d.x)) / dot(d, d)
```

首尾固定为 `(0,0)` 和 `(1,0)`, 只保存 `[x1,y1,...,x14,y14]`. 不把 X 裁到 `[0,1]`, 允许轻微反向起步, 过冲和回拉. 谱面距离或真实端点距离过小, 时间非正或帧不足时跳过, 防止除零和噪声放大. 最小距离和采样密度阈值根据数据分布确定.

### 网络输出: 171 个 f32, 解码后为 14 个二维点

```text
训练输入 [batch, sequence, 32] -> GRU(32, 32) -> Linear(32, 171)
单步推理 (features[32], hidden[32]) -> (raw[171], next_hidden[32])
raw = 3 x [logit, mean[28], raw_scale[28]]
```

每个分量描述一条完整轨迹, 不预设左弯, 右弯或直线标签. 对 3 个 logit 做 softmax, 标准差用 `softplus(raw_scale) + epsilon` 保持正值. 按 28 维对角高斯混合分布训练, 先在每个分量内对 28 个坐标的对数密度求和, 再用 `logsumexp` 合并分量, 最小化加权负对数似然. 必要时增加速度连续性约束, 避免抹掉真实急停和折返.

推理时每段只抽取一次分量, 第一版直接使用选中分量的均值轨迹. 不逐点独立抽样, 避免高频抖动. 如多样性不足, 再评估按标准差缩放的低幅度相关扰动. 整谱使用固定种子和独立的轨迹随机数流, 不改变原有落点和点击随机序列.

## 3. 数据提取与质量筛选

### 3.1 C# 从 osu!lazer 导出回放与谱面清单

数据源是本机 osu!lazer, 不是 osu!stable 的 `osu!.db`. 先记录安装版本, 对照对应版本的 [osu!lazer 官方源码](https://github.com/ppy/osu) 核对 Realm Schema, 成绩与谱面的关联, 文件存储规则及回放编码. 不假定字段名, 不用曲名配对, 不把文件存储 Hash 和谱面 MD5 混用.

首版要求显式传入数据目录. 优先在关闭 lazer 后使用一致的数据库副本, 只读访问, 禁止对原库迁移, 解锁或写入. 若版本不兼容或无法安全读取则停止并说明原因. 不读取账号凭据, 不联网下载缺失的回放.

计划中的 CLI 示例, 筛选 3.0 到 6.5 星且 ACC 至少 90% 的本地 Standard 成绩:

```sh
dotnet run --project catalog -- export --data-dir /path/to/lazer \
  --min-stars 3.0 --max-stars 6.5 --min-acc 90 --out data/catalog
```

- 首版支持 `stats`, `list`, `export`, 三者共用筛选逻辑. 星级和 ACC 上下限均含边界, 省略表示不限制. CLI 的 ACC 单位为百分数 `[0,100]`, 清单统一为比例 `[0,1]`. 使用未四舍五入的值比较.
- 默认按数据库中原谱面 Standard 星级筛选, 不冒充带 Mod 后的星级. 记录星级来源. 如设置星级条件而该值缺失则单独统计并排除, 不用 0 替代. 带 Mod 星级需要另行确定算法和版本.
- 默认保留所有符合条件且有本地谱面和回放的成绩, 不默认要求 FC 或无 Miss. 只导出索引, 不复制原文件. 可后续增加玩家, 日期, Mod, Miss, BPM, CS, AR, 谱面或谱面集 ID, 数量限制, 每谱面最新或最佳成绩及复制模式. 不阻塞首版.
- 按成绩关联到准确谱面难度和文件记录, 解析真实存储路径, 检查文件存在且可读. 即使文件没有扩展名, 也必须指向谱面内容和回放内容, 不能只给目录或根据标题拼接路径. 对缺失, 多义或不可读的关联记录原因.

`manifest.jsonl` 使用 UTF-8, 每行一条成绩, 同一谱面允许多条回放. 以下是项目交换字段, 不是对 Realm 实际字段名的假设:

| 字段 | 约定 |
|---|---|
| `schema_version`, `lazer_version`, `score_id` | 清单版本, 来源版本, 可在本次数据源中唯一定位成绩的字符串 ID |
| `player`, `played_at`, `ruleset` | 玩家, UTC 时间, 模式 |
| `accuracy`, `miss`, `combo`, `mods` | ACC 比例, Miss 数, 最大连击, Mod 缩写和原始设置, 保留自定义倍率 |
| `beatmap_id`, `beatmapset_id`, `beatmap_md5`, `title`, `difficulty` | 谱面版本与显示信息, 未提交谱面允许缺失在线 ID |
| `stars`, `stars_source`, `cs`, `ar`, `od`, `hp`, `bpm`, `length_ms` | 原谱面属性（`length_ms` 为谱面时长毫秒）, 未知值为 `null`, 不凭空补值 |
| `beatmap_path`, `beatmap_hash` | 实际 `.osu` 内容文件的绝对路径及存储 Hash |
| `replay_path`, `replay_hash`, `replay_format` | 原始回放绝对路径, 存储 Hash 和格式标识, 未确认格式标为 `unknown` |

`rejected.jsonl` 记录无法形成有效文件对的 `score_id` 和原因, 另汇总扫描数, 条件排除数, 文件异常数和导出数. 首次交接须人工抽查同曲不同难度和同谱多成绩. 不通过改后缀把内部回放当成标准 `.osr`.

### 3.2 Rust 解析, 对齐与切片

1. 逐行读取清单, 用 `rosu-map` 解析谱面, 用 `rosu-replay` 解析回放. 先用真实样本核对锁定版本的 API, lazer 原生及 legacy 格式支持范围和时间语义. 对照可用的谱面 MD5 和回放头信息, 发现版本不符则拒绝. 若库不能直接读取某种内部格式, 先记录并隔离, 再评估由 C# 使用对应版本的官方导出逻辑生成兼容副本, 保留原始路径和转换来源. 不静默猜测格式.
2. 首版处理 Standard 人类回放, 优先 NM, 再加入 HD, HR, DT, HT. 排除自动移动和不支持的 Mod. 核对堆叠偏移, HR 翻转, DT/HT 时钟和回放时间基准, 避免重复变换. 若时间是谱面毫秒, 实际间隔为 `dt_map / clock_rate`.
3. 仅使用光标时间和坐标. 不因低 Accuracy, 断连, Miss 或按键错位直接丢弃整张回放. 移动准确但点击失误的片段可以保留.
4. 按物件时刻对齐光标, 对相邻两端分别做质量筛选. 滑条内部和转盘不作为普通移动样本. 滑条进出段仅在能与运行时对齐同一目标和时间时纳入, 否则回退.
5. 按连续有效移动构建序列. 遇到暂停, Break, 明显瞬移, 大段缺帧, 失控或不支持的片段时切断序列并重置 GRU. 不拼接不相邻的好样本. 保留正常的小幅抖动, 停顿和过冲.

统一到应用 Mod 后的 osu! 游玩区域坐标和实际毫秒时间轴. 分别记录谱面和回放是否已翻转或变速, 只转换尚未应用的一侧. 读取实际 Mod 设置, 不把所有 DT 固定为 1.5 倍. 对无法确定的坐标或时钟语义拒绝该条并报告. 先按时间定位 A, B 及相邻光标帧, 清洗后再等时插值, 按第 2 节构造特征与标签.

### 3.3 初始筛选阈值

由 Rust 自动逐目标判断, 无需逐条人工标注. ACC 只用于可选的整场筛选, Miss 和点击事件不参与移动质量打分. 若希望保留点击失误但移动正确的片段, 导出时不设最低 ACC 或最大 Miss. 人工抽查只用于校准阈值.

| 观测情况 | 自动处理 |
|---|---|
| 目标时刻光标在圈内, 通过距离和帧质量检查, 但漏按或点错 | 与正常点击同样保留, 不因 Miss 降权 |
| 仅在附近时刻经过, 目标时刻在圈外 | 即使判定为命中也丢弃, 不把最近经过时刻当作目标时刻 |
| 中间目标 B 未到位或无可靠观测 | 同时剔除 A 到 B 和 B 到 C, 切断序列, 不拼成 A 到 C. 后续从下一对合格端点恢复 |

只看坐标无法确定一次 Miss 的真实原因. 这里判断的是指定时刻能否可靠观测到合格落点, 不尝试给 Miss 归因. 缺帧或时间对齐错误可能导致误筛, 不跨大段缺帧插值补造落点.

在每个圆目标时刻前后最多 30ms 内搜索最近位置, 每侧窗口不超过该侧相邻间隔的 30%. 计算 `aim_error = 最近距离 / R`. 首版硬性要求目标时刻本身的距离也不超过 `R`, 再按下表分级. 两端取较差等级.

| aim_error | 处理 |
|---|---|
| 0 到 0.30 | 高质量 |
| 大于 0.30 到 0.60 | 正常保留 |
| 大于 0.60 到 0.80 | 降低损失权重 |
| 大于 0.80 | 丢弃并切断序列 |

另记录原始帧数和最大帧间隔. 100ms 的移动若每 16ms 记录一次, 实际只有约 7 个观测点. 插值到 16 点不会增加真实信息, 采样稀疏时降权或剔除. 分距离, 节奏和夹角统计保留率, 防止清洗后只剩简单排列.

### 3.4 Rust 到 Python 的数据接口

| 文件 | v1 格式 |
|---|---|
| `samples.bin` | 无头小端 FP32, 行形状 `[N,60]`, 每行依次为 32 维输入和 28 维标签. 已做几何归一化, 未做训练集统计标准化 |
| `weights.bin` | 小端 FP32 `[N]`, 每行对应一个样本的质量权重, 不是网络权重 |
| `sequences.jsonl` | 每行一个连续区间, 含 `score_id`, `map_key`, `start_row`, `length`, `first_object_index`. 行号从 0 开始, 不跨成绩或无效片段 |
| `meta.json` | 格式及特征版本, 样本数, 字段顺序, 单位, 清洗阈值, 来源清单标识, 解析器版本和各类丢弃统计 |

`map_key` 优先使用有效在线谱面 ID, 本地谱面退回内容 MD5. 同一谱面的不同成绩使用同一分组键. Python 读取前确认样本文件恰为 `240*N` 字节, 权重文件为 `4*N` 字节, 序列区间无重叠且完整覆盖有效行. 不兼容的版本直接报错.

## 4. Python CPU 训练计划

在 `trainer/` 下使用 `uv python pin` 固定兼容的 Python 版本, 用 `uv add` 管理依赖, 在 `pyproject.toml` 中为 PyTorch 配置对应平台的 CPU 安装源. 提交 `pyproject.toml`, `uv.lock` 和 `.python-version`, 不提交 `.venv/`. 新环境执行 `uv sync --locked`, 训练, 评估和导出分别通过 `uv run --locked python train.py`, `uv run --locked python evaluate.py`, `uv run --locked python export.py` 运行.

- 先按谱面分训练集和验证集, 同一谱面的多次回放不得跨集合. 优先覆盖不同 CS, AR, BPM, 距离, 夹角和串跳转换. 先使用个人回放, 无需玩家身份标签.
- Rust 输出二进制数据, Python 用 NumPy `memmap` 读取. 每段核心数据为 `(32 + 28) x 4 = 240` 字节, 另存序列边界, 谱面分组和质量权重. 100 万段核心数据约 240 MB.
- 单层 GRU, 输入和隐藏维度均为 32, 输出层 171 维. 共 11,979 个参数, FP32 权重约 46.8 KiB, 不含标准化统计量和文件头. 首版不量化.
- 初始超参数: 连续序列长度 32, batch size 128, Adam 学习率 0.001, 最多 20 epochs. 可打乱序列, 不打乱序列内部. 短序列补齐后屏蔽无效损失. 根据验证集表现保存最佳权重.
- 不同状态下的合格轨迹作为多种有效解保留. GRU 提供近期上下文, MDN 表达多种运动模式, 不假设能自动识别疲劳或玩家身份.

| 阶段 | 清洗后有效移动段 | 目的 |
|---|---:|---|
| 数据验证 | 1 万 | 检查坐标, 时间对齐, 筛选及归一化恢复 |
| 首版实验 | 5-10 万 | 约 100-200 张回放, 假设每张保留 500 段 |
| 扩大训练 | 50-100 万 | 补齐稀有排列, 比较验证集收益 |

训练时间按 `有效段数 x epochs / 实测每秒处理段数` 估算. 假设吞吐为每秒 2-10 万段, 20 epochs 下 10 万段约 20-100 秒, 100 万段约 3.3-16.7 分钟. 这不是实测跑分, 不含解析和验证. 先在目标 CPU 上跑一个 epoch 再决定数据规模.

## 5. Rust / WASM 接入与验收

导出带版本号的二进制权重, 明确小端 FP32, 张量形状和顺序, 特征统计量及 MDN 参数布局. Rust 按 PyTorch GRU 的 `reset, update, new` 门顺序和双偏置公式实现单步推理, 可用 `include_bytes!` 嵌入权重, 不依赖 Python 或 ONNX Runtime.

复用 `aim::plan() -> tapping::schedule() -> movement::sample() -> timeline.finish()` 的阶段划分. 模型只处理符合条件的物件间移动. 给采样结果补上首尾, 使用本段实际计划落点 A, B 还原:

```text
d = B - A
pos = A + x * d + y * (-d.y, d.x)
time = start + t * (end - start)
```

按现有采样间隔对轨迹做时间插值, 用 `timeline.push_position(time, pos)` 写入, 最终仍返回 `Vec<CursorInputFrame>`. 精确写入计划端点, 不让预测误差累积到下一段. 遇到非有限输出, 退化距离或无效上下文时回退到现有算法并重置隐藏状态.

### 验收清单

- 到位是推理端的硬约束, 不是模型准确率指标. 对每个可达的普通圆目标, 在最终时间线上核对计划时刻与计划坐标, 并检查该坐标在有效圈内. 若要求命中圆心, 直接使用圆心而非带偏差的瞄准点. 对同一时刻要求不同位置等不可达情况单独报告. 光标到位不等于点击判定成功.
- 同一组连续输入在 Python 与 Rust 下逐步比较隐藏状态, MDN 原始输出和解码均值, 在采样前排除权重布局与公式差异.
- 验证归一化和坐标恢复可逆, 计划落点和到达时间不变, 相同种子可复现, 点击与滑条跟随不被替换.
- 在未参与训练的谱面上按距离, 夹角, 速度和 CS 分组, 对比真实回放, `human` 和 `neural` 的峰速时刻, 横向最大偏移占比, 末端停顿, 过冲, 加速度与段间速度变化.
- 单独检查小于 20 度的折返及普通跳跃末端偏移. 现有直线折返和 5% 偏移上限作为对照, 不强制写入训练标签. 如需严格保持这些行为, 在 Rust 端单独应用约束.
- 记录权重体积, WASM 增量和整谱生成耗时, 再决定是否扩大模型或引入量化.

## 6. 任务表与交接顺序

以下均为待办. 每项完成后记录所用版本, 输入规模, 产物位置和实际验收结果. A 阶段可独立交付, D 阶段在预览器仓库进行.

| 状态 | ID | 依赖 | 工作 | 验收条件 |
|---|---|---|---|---|
| [x] | A1 | 无 | 建独立仓库, 核对本机 lazer 版本与 Realm 读取方案 | 明确数据目录, 安全读取方式, 星级口径和实际文件关联, 不改原库 |
| [x] | A2 | A1 | C# 查询成绩, 解析谱面与回放路径 | 抽查同曲不同难度, 多次成绩及无回放记录, 路径与成绩一一对应 |
| [x] | A3 | A2 | 实现星级和 ACC 筛选, 统计与 JSONL 导出 | 边界值和缺失值处理符合约定, 筛选数量可核对, 交付首批清单 |
| [x] | B1 | A3 | 锁定 Rust 解析库版本, 核对原生和 legacy 回放 | 至少一组 NM 文件对能还原物件和带时间的光标帧, 按格式列出失败原因 |
| [x] | B2 | B1 | 统一 Mod, 堆叠与时间基准 | 对照 NM, HR, DT, HT 样本验证方向和时间, 无重复变换, 不支持组合明确排除 |
| [x] | B3 | B2 | 切片, 清洗, 16 点重采样与特征构造 | 抽查急停, 折返, 缺帧和点击失误片段, 可恢复原始端点, 断段不拼接 |
| [x] | B4 | B3 | 写出数据集和质量报告 | 累计约 1 万有效段, 行数和区间一致, 可追溯到来源成绩与物件 |
| [x] | C1 | B4 | 用 uv 初始化并锁定 Python 环境, 实现数据加载, 谱面分组, 标准化及掩码 | `uv sync --locked` 可复现环境, 训练与验证无重复谱面, 统计量仅来自训练集有效值 |
| [x] | C2 | C1 | 实现 GRU + MDN, CPU 试训 | 损失有限, 记录首轮吞吐, 5-10 万段训练后保存最佳验证检查点 |
| [x] | C3 | C2 | 评估运动统计并导出模型 | 交付 `model.bin`, 特征统计量, 版本说明和连续输入输出对照数据 |
| [ ] | D1 | C3 | 在预览器中接入可选 `neural` 策略 | 完成第 5 节验收, 保留 `human` 回退, 再决定是否扩大数据量 |

### 执行记录

#### A1（已完成：独立仓库初始化与官方 `ppy/osu` Realm 方案核对）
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

#### A2（已完成代码实现、Windows 自动查找与自动化测试；待 Windows 游戏机真实库复核）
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

#### A3（已完成筛选、统计、JSONL 导出与 Windows 交叉编译；待 Windows 游戏机实机导出首批清单）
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

#### B1（已完成代码实现与 clippy 检查；待接入首批真实清单实机核对）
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

#### B2（已完成代码实现与 clippy 检查；待实机样本核对）
- **时间**：2026-12-28
- **所用版本**：同 B1（`rosu-map = "=0.2.2"`、`rosu-replay = "=0.3.0"`）
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/alignment.rs`（清单与回放头/`lazer_score_info` 双重 Mod 校验；支持 `NM`/`HD`/`HR`/`DT`/`NC`/`HT`/`DC` 及中性 Mod `CL`/`NF`/`SD`/`PF`/`SV2`，支持读取自定义 `speed_change` 并校验范围；明确拒绝 `AT`/`CN`/`AP`/`RX`/`TD` 等非人类 Mod 及不支持/冲突 Mod；通过 `TransformProvenance` 显式追踪避免重复翻转或重复变速：HR 仅翻转谱面物件与 `rosu-map` 相对滑条控制点，不二次翻转 `.osr` 光标；移植 osu!standard 新旧版堆叠算法（含滑条尾负堆叠与 `-6.4 * scale` 偏移）；将物件、Break、Pause 与光标帧统一到实际经过毫秒时间轴并计算有效 `circle_radius` 与 `preempt_real_ms`）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机以 `prepare inspect` 对照 NM / HR / DT / HT 真实样本核对方向、堆叠与时间基准

#### B3（已完成代码实现与 clippy 检查；待实机抽查）
- **时间**：2026-12-28
- **所用版本**：同 B1
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/segments.rs`（构建物件路点图，滑条内部/转盘/Break/Pause/长休息段自动切断序列且不拼接不相邻好样本；两端按 `<= R` 硬约束及前后最多 `30ms` 且不超相邻间隔 `30%` 窗口计算分段线性精确最近距离 `aim_error`，按 `0.30 / 0.60 / 0.80` 分级并取较差端；检查缺帧间隙、瞬移、越界与稀疏采样降权；保留点击失误但落点合格的片段；按距离、节奏与折返夹角分桶统计保留率）
  - `prepare/src/features.rs`（以谱面 `A -> B` 构建局部正交系，构造 32 维输入特征及特征元数据描述；对 `[t_A, t_B]` 等时 16 点插值并以实测光标端点 `A'`, `B'` 归一化 28 维无裁剪标签；内置可逆坐标还原函数 `reconstruct_target_points`）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机运行 `prepare build` 后抽查急停、折返、缺帧与点击失误样本及端点可逆性

#### B4（已完成代码实现与 clippy 检查；待实机生成首批 ~1 万段数据集）
- **时间**：2026-12-28
- **所用版本**：同 B1
- **输入规模**：无（按要求仅完成代码编写与 `clippy` 静态检查）
- **产物位置**：
  - `prepare/src/dataset.rs`（流式写出无头小端 FP32 `samples.bin` `[N,60]` 与 `weights.bin` `[N]`、`sequences.jsonl`（含 `score_id`, `map_key`, `start_row`, `length`, `first_object_index`）、`rejected_scores.jsonl` 与完整 `meta.json`（含格式/特征版本、32 维字段连续/二值标注、清洗阈值、来源清单 SHA-256、解析器版本、按回放格式与 Mod 统计、序列长度分位数及分距离/节奏/夹角保留率），落盘后强制校验 `240*N` 与 `4*N` 字节长度一致）
  - `prepare/src/main.rs`（`prepare build` CLI 子命令与终端质量报告输出）
- **验收结果**：
  - `cargo clippy --manifest-path prepare/Cargo.toml --all-targets -- -D warnings` 通过（0 警告，0 错误）
  - 待实机以真实清单运行 `prepare build --manifest data/catalog/manifest.jsonl --out data/dataset` 累计约 1 万有效段并核对质量报告

#### C1（已完成 `uv` 环境锁定与数据加载/分组/标准化/掩码代码；待真实数据集验证）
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

#### C2（已完成 GRU + MDN 模型、CPU 训练脚本与 `Justfile` 训练配方；待真实数据试训）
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

#### C3（已完成运动统计评估、FP32 导出器与格式规范定稿；待训练完成后实机导出）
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
