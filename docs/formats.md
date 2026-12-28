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
