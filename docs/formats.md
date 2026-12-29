# Data & Model Format Specifications

Versioned contracts between pipeline stages (`catalog` -> `prepare` -> `trainer` -> runtime).
Details are aligned with [NEURAL_TRAINING.md](NEURAL_TRAINING.md).

## 1. Catalog Manifest (`data/catalog/`)

### `manifest.jsonl` (v1)

UTF-8 JSON Lines, one local Standard score per line (multiple scores per beatmap allowed).

| Field | Description |
|---|---|
| `schema_version`, `lazer_version`, `score_id` | Manifest schema version, source lazer version, unique string score identifier |
| `player`, `played_at`, `ruleset` | Player name, UTC timestamp, ruleset |
| `accuracy`, `miss`, `combo`, `mods` | Accuracy ratio `[0, 1]`, miss count, max combo, mod acronyms & raw settings (including custom rates) |
| `beatmap_id`, `beatmapset_id`, `beatmap_md5`, `title`, `difficulty` | Beatmap identity and metadata (`beatmap_id` / `beatmapset_id` may be null for unsubmitted maps) |
| `stars`, `stars_source`, `cs`, `ar`, `od`, `hp`, `bpm`, `length_ms` | Base beatmap attributes (`null` when unavailable; `length_ms` is beatmap duration in ms) |
| `beatmap_path`, `beatmap_hash` | Absolute path to `.osu` content file and storage hash |
| `replay_path`, `replay_hash`, `replay_format` | Absolute path to replay file, storage hash, and format tag (`unknown` if unconfirmed) |

### `rejected.jsonl` (v1)

UTF-8 JSON Lines recording `score_id` and rejection reason for scores that cannot form a valid `(beatmap, replay)` pair.

## 2. Prepared Dataset (`data/dataset/`)

| File | Format (v1) |
|---|---|
| `samples.bin` | Headerless little-endian `f32`, shape `[N, 60]` (`240 * N` bytes): 32 input features followed by 28 target coordinates (`[x1, y1, ..., x14, y14]`). Geometrically normalized; dataset standardization is applied in `trainer`. |
| `weights.bin` | Headerless little-endian `f32`, shape `[N]` (`4 * N` bytes): per-sample quality weights. |
| `sequences.jsonl` | Contiguous valid segment spans: `score_id`, `map_key`, `start_row`, `length`, `first_object_index` (0-indexed, non-overlapping, covering all valid rows). |
| `meta.json` | Format & feature versions, sample count `N`, field order, units, filtering thresholds, source manifest ID, parser versions, and rejection counts. |

## 3. Exported Model (`runs/<run>/export/`)

Exported by `trainer/export.py` with zero local filesystem paths, zero player info, and zero beatmap/replay identifiers.

### Artifacts

| File | Description |
|---|---|
| `model.bin` | Self-contained versioned little-endian binary (`48,252` bytes for default `32/32/3/28`) containing header, feature standardization stats, and FP32 GRU + Linear weights |
| `feature_stats.json` | Human-readable standardization statistics (`mean[32]`, `std[32]`, `continuous_mask[32]`, `valid_counts[32]`, invalid context segment zeroing rule) |
| `model_meta.json` | Format & feature versions, SHA-256, CRC32, exact byte offsets, GRU/MDN mathematical contract, and round-trip verification max absolute error |
| `reference_io.json` | Anonymous multi-step sequences with step-by-step `raw_features`, `standardized_features`, `hidden_out`, `mdn_raw`, `logits`, `probs`, `means`, and `scales` for Rust/WASM parity checks |

### `model.bin` Binary Layout (Format v1)

All multi-byte fields are **little-endian**; all floating-point arrays are C-contiguous row-major **`f32`**.

#### Header (`48` bytes, struct `<8s8IfI`)

| Offset | Type | Field | Value (v1 default) |
|---:|---|---|---|
| `0` | `[u8; 8]` | `magic` | `b"OSUCM001"` |
| `8` | `u32` | `format_version` | `1` |
| `12` | `u32` | `feature_version` | `1` |
| `16` | `u32` | `input_dim` (`I`) | `32` |
| `20` | `u32` | `hidden_dim` (`H`) | `32` |
| `24` | `u32` | `num_components` (`K`) | `3` |
| `28` | `u32` | `target_dim` (`D`) | `28` |
| `32` | `u32` | `output_dim` (`O`) | `171` (`K * (1 + 2 * D)`) |
| `36` | `u32` | `flags` | `0` (PyTorch GRU `r, z, n` dual-bias + MDN `K x [logit, mean, raw_scale]`) |
| `40` | `f32` | `scale_eps` | `0.001` (default) |
| `44` | `u32` | `payload_crc32` | IEEE CRC32 of all bytes from offset `48` to EOF |

#### Payload (`48,204` bytes; total `model.bin` = `48,252` bytes)

| Offset | Type | Shape | Field | Notes |
|---:|---|---|---|---|
| `48` | `f32` | `[32]` | `feature_mean` | `0.0` for binary columns (`4, 9, 14, 19, 24, 29, 30`) |
| `176` | `f32` | `[32]` | `feature_std` | `1.0` for binary or near-constant (`< 1e-6`) columns |
| `304` | `u8` | `[32]` | `continuous_mask` | `1` = continuous, `0` = binary |
| `336` | `f32` | `[96, 32]` | `gru_weight_ih_l0` | Row blocks: `[0..32) W_ir`, `[32..64) W_iz`, `[64..96) W_in` |
| `12624` | `f32` | `[96, 32]` | `gru_weight_hh_l0` | Row blocks: `[0..32) W_hr`, `[32..64) W_hz`, `[64..96) W_hn` |
| `24912` | `f32` | `[96]` | `gru_bias_ih_l0` | `[b_ir, b_iz, b_in]` |
| `25296` | `f32` | `[96]` | `gru_bias_hh_l0` | `[b_hr, b_hz, b_hn]` |
| `25680` | `f32` | `[171, 32]` | `head_weight` | Linear head `W_head` |
| `47568` | `f32` | `[171]` | `head_bias` | Linear head `b_head` (ends at `48252`) |

#### Runtime Inference Contract (Rust / WASM)

1. **Standardization**: For `j in 0..32`, if `continuous_mask[j] == 1` compute `(raw[j] - feature_mean[j]) / feature_std[j]`, else keep `raw[j]`. Then for each context segment `s in 0..5`, if `raw[5*s + 4] <= 0.5`, set `x[5*s .. 5*s + 5] = 0.0`.
2. **Single-step GRU** (initial `h = 0` at start of every contiguous sequence):
   - `r = sigmoid(W_ir @ x + b_ir + W_hr @ h + b_hr)`
   - `z = sigmoid(W_iz @ x + b_iz + W_hz @ h + b_hz)`
   - `n = tanh(W_in @ x + b_in + r * (W_hn @ h + b_hn))`
   - `h_next = (1 - z) * n + z * h`
3. **MDN head**: `raw_out = W_head @ h_next + b_head` (`171` floats), split into `K = 3` contiguous blocks of `57` floats `[logit, mean[28], raw_scale[28]]`; `probs = softmax(logits)`, `scales = softplus(raw_scale) + scale_eps`. Sample 1 component per segment using a dedicated seeded RNG stream and decode its `mean[28]` (`14` interior points, prepending `(0, 0)` and appending `(1, 0)`).
## V2 小批量数据契约（cursor-v2.1）

从仓库根目录运行，输出目录必须尚不存在。默认读取冻结的 train_pilot，--limit N 只取前 N 份。--validation 切换到 validation_pilot，不能与 --benchmark 同用。阈值和步长应先在训练集确定。

~~~powershell
cargo run --release --manifest-path prepare/Cargo.toml -- build-v2 --out data/dataset_v2/pilot1 --benchmark
cargo run --release --manifest-path prepare/Cargo.toml -- build-v2 --out data/dataset_v2/pilot4 --threads 4
uv run --project trainer python trainer/dataset_v2.py data/dataset_v2/pilot1 --compare data/dataset_v2/pilot4 --examples 2
~~~

- steps.bin 每行 148 字节，无头，小端 FP32 共 37 列。列号从 0 开始。0–2 为步长 ms、半径 px、预读 ms，3–4 为位置权重、速度掩码。5–28 按时间顺序存四组 (qx,qy,in_x,in_y,out_x,out_y)，q 为游戏坐标 px，来去方向为单位向量或零。29–36 为四组 (p−q)/R 的 x,y。子点在步长的 1/4、2/4、3/4、4/4。默认 --step 64，也支持 32。先还原绝对位置，再线性插值。
- 各序列首行从 (256,192) 预热，两项权重均为 0。支撑帧间隔超过 32 ms 的步位置权重为 0.5，其余为 1。当前和前步权重均为 1 时速度有效。暂停、休息、转盘、无覆盖、超过 64 ms 的空隙和 2 ms 内超过 256 px 的疑似瞬移断开序列。点击与事件标签不参与断开。
- sequences.jsonl 每行一段，含 score_id、map_key、md5、首行原因 reason、真实毫秒 start/end、行范围 [first,stop) 和按起始时刻统计的物件范围 [object_first,object_stop)。跨步共享时间边界，物件范围仅供统计。rejected.jsonl 记录成绩或排除区间及原因。
- events.jsonl 每个非转盘物件一行，以 score_id 和 object 唯一定位。time 为真实毫秒，arrival、press、enter、exit、slow 为相对头部时间 ms。at、near 为固定轴误差除以 R。最近点在相邻目标中点和 ±50 ms 限定的帧及窗口端点中搜索。边界、驻留、多解、同位或未进入时 valid 为假。按键单独匹配左闭右开窗口。缺失字段或 null 表示对应监督无效，零是有效数值。
- motion 的 at/near 为来跳轴和法向投影，peak/back 为峰值和回撤量（R），duration 为回撤 ms。越过中心且回撤至少 0.1 R 为回拉候选。slider 的 ball_range/cursor_range 为包围盒对角线，travel 为光标路程，tail_error/repeat_error 为尾部和折返误差，均以 R 计。ratio 为光标与球路程比。held 为按住时间比例。last_close 和 depart 相对尾点计 ms。early 要求曾进入尾点一倍半径、末段持续至少 24 ms 靠近下一目标且尾时在圈外。compact 要求多行程、≤180 ms 和覆盖≤2 R，still 要求驻留范围≤0.5 R。均为候选规则，不代表游戏判定。
- meta.json 最后写入，记录版本、来源与冻结清单 SHA-256、阈值、行数、有效步数、事件数和四个数据文件的 SHA-256。Python 加载时核对冻结来源、切分、范围、掩码和计数。--compare 比较元数据及数据文件摘要。计时报告不参与一致性比较。
- benchmark.json 交叉比较 32/64 ms、线性/最近邻、完整支撑/每五帧留出第三帧。两种支撑均只在同一抽样规则下计误差，held_out 字段在完整支撑时表示抽样点自重建。峰值保留率为来跳方向正峰在原时刻仍保留至少 80% 幅度的比例。label_bytes 只计有效步残差，steps_per_second 计重建与统计，不含解码和文件写入。
