"""FP32 model weights, standardization statistics, and cross-language reference export (stage C3).

Privacy & artifact hygiene (`docs/NEURAL_TRAINING.md` section 1):
Exported artifacts (`model.bin`, `feature_stats.json`, `model_meta.json`, `reference_io.json`)
contain zero local filesystem paths, zero player identifiers, zero beatmap/replay metadata,
and zero `score_id` / `map_key` strings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset import (
    BeatmapSplit,
    EXPECTED_INPUT_FIELDS,
    FEATURE_VERSION,
    FeatureStandardizer,
    INPUT_DIM,
    NUM_CONTEXT_SEGMENTS,
    PreparedDataset,
    SEGMENT_STRIDE,
)
from model import (
    CursorTrajectoryModel,
    ModelSpec,
    decode_mdn,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "dataset"

MODEL_BIN_MAGIC = b"OSUCM001"
MODEL_FORMAT_VERSION = 1
FEATURE_VERSION_INT = 1
HEADER_STRUCT = struct.Struct("<8s8IfI")  # 48 bytes total
HEADER_BYTES = HEADER_STRUCT.size  # 48
EXPORT_TOLERANCE = 1e-5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export trained checkpoint to versioned FP32 model.bin + stats + Rust/WASM reference IO."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing best.pt (and optionally split.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (defaults to <run-dir>/best.pt).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Export output directory (defaults to <run-dir>/export).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Optional prepared dataset directory to sample real held-out sequences for reference_io.json.",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=None,
        help="Optional split.json path (defaults to <run-dir>/split.json).",
    )
    parser.add_argument(
        "--num-val-seqs",
        type=int,
        default=3,
        help="Number of held-out validation sequences to include in reference_io.json when dataset is available.",
    )
    parser.add_argument(
        "--max-ref-steps",
        type=int,
        default=16,
        help="Maximum timesteps per reference sequence in reference_io.json.",
    )
    return parser.parse_args()


def _as_le_f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype="<f4").tobytes()


def serialize_model_bin(
    model: CursorTrajectoryModel,
    standardizer: FeatureStandardizer,
) -> tuple[bytes, list[dict[str, Any]], int]:
    """Serialize header, standardization stats, and FP32 weights into `model.bin` format v1."""
    spec = model.spec
    state = model.state_dict()

    w_ih = state["gru.weight_ih_l0"].detach().cpu().numpy().astype("<f4", copy=False)
    w_hh = state["gru.weight_hh_l0"].detach().cpu().numpy().astype("<f4", copy=False)
    b_ih = state["gru.bias_ih_l0"].detach().cpu().numpy().astype("<f4", copy=False)
    b_hh = state["gru.bias_hh_l0"].detach().cpu().numpy().astype("<f4", copy=False)
    head_w = state["head.weight"].detach().cpu().numpy().astype("<f4", copy=False)
    head_b = state["head.bias"].detach().cpu().numpy().astype("<f4", copy=False)

    expected_shapes = {
        "gru_weight_ih_l0": (3 * spec.hidden_dim, spec.input_dim),
        "gru_weight_hh_l0": (3 * spec.hidden_dim, spec.hidden_dim),
        "gru_bias_ih_l0": (3 * spec.hidden_dim,),
        "gru_bias_hh_l0": (3 * spec.hidden_dim,),
        "head_weight": (spec.output_dim, spec.hidden_dim),
        "head_bias": (spec.output_dim,),
    }
    tensors = [
        ("gru_weight_ih_l0", w_ih),
        ("gru_weight_hh_l0", w_hh),
        ("gru_bias_ih_l0", b_ih),
        ("gru_bias_hh_l0", b_hh),
        ("head_weight", head_w),
        ("head_bias", head_b),
    ]
    for name, arr in tensors:
        if arr.shape != expected_shapes[name]:
            raise ValueError(f"Tensor {name} shape {arr.shape} != expected {expected_shapes[name]}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Tensor {name} contains non-finite values; aborting export.")

    mean_arr = np.ascontiguousarray(standardizer.mean, dtype="<f4")
    std_arr = np.ascontiguousarray(standardizer.std, dtype="<f4")
    cont_mask_u8 = np.ascontiguousarray(standardizer.continuous_mask.astype(np.uint8))

    sections: list[tuple[str, str, list[int], bytes]] = [
        ("feature_mean", "f32", [spec.input_dim], _as_le_f32_bytes(mean_arr)),
        ("feature_std", "f32", [spec.input_dim], _as_le_f32_bytes(std_arr)),
        ("continuous_mask", "u8", [spec.input_dim], cont_mask_u8.tobytes()),
    ]
    for name, arr in tensors:
        sections.append((name, "f32", list(arr.shape), _as_le_f32_bytes(arr)))

    payload_parts: list[bytes] = []
    layout_manifest: list[dict[str, Any]] = []
    offset = HEADER_BYTES
    for name, dtype, shape, raw_bytes in sections:
        layout_manifest.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "byte_offset": offset,
                "byte_length": len(raw_bytes),
            }
        )
        payload_parts.append(raw_bytes)
        offset += len(raw_bytes)

    payload = b"".join(payload_parts)
    payload_crc32 = zlib.crc32(payload) & 0xFFFFFFFF

    header = HEADER_STRUCT.pack(
        MODEL_BIN_MAGIC,
        MODEL_FORMAT_VERSION,
        FEATURE_VERSION_INT,
        spec.input_dim,
        spec.hidden_dim,
        spec.num_components,
        spec.target_dim,
        spec.output_dim,
        0,  # flags: bit 0 = PyTorch GRU (r, z, n) dual bias; bit 1 = MDN K x [logit, mean, raw_scale]
        float(spec.scale_eps),
        payload_crc32,
    )
    return header + payload, layout_manifest, payload_crc32


def load_model_bin(blob: bytes) -> dict[str, Any]:
    """Independent binary reader mirroring the exact Rust/WASM loader for round-trip verification."""
    if len(blob) < HEADER_BYTES:
        raise ValueError(f"model.bin too small ({len(blob)} bytes < {HEADER_BYTES}).")

    (
        magic,
        format_version,
        feature_version,
        input_dim,
        hidden_dim,
        num_components,
        target_dim,
        output_dim,
        flags,
        scale_eps,
        payload_crc32,
    ) = HEADER_STRUCT.unpack_from(blob, 0)

    if magic != MODEL_BIN_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}; expected {MODEL_BIN_MAGIC!r}.")
    if format_version != MODEL_FORMAT_VERSION:
        raise ValueError(f"Unsupported format_version={format_version}.")
    if feature_version != FEATURE_VERSION_INT:
        raise ValueError(f"Unsupported feature_version={feature_version}.")

    payload = blob[HEADER_BYTES:]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != payload_crc32:
        raise ValueError(f"Payload CRC32 mismatch: actual={actual_crc:#x} != header={payload_crc32:#x}.")

    pos = HEADER_BYTES

    def take_f32(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal pos
        count = int(math.prod(shape))
        nbytes = count * 4
        arr = np.frombuffer(blob, dtype="<f4", count=count, offset=pos).reshape(shape).copy()
        pos += nbytes
        return arr

    def take_u8(count: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(blob, dtype=np.uint8, count=count, offset=pos).copy()
        pos += count
        return arr

    feature_mean = take_f32((input_dim,))
    feature_std = take_f32((input_dim,))
    continuous_mask = take_u8(input_dim).astype(bool)

    gru_w_ih = take_f32((3 * hidden_dim, input_dim))
    gru_w_hh = take_f32((3 * hidden_dim, hidden_dim))
    gru_b_ih = take_f32((3 * hidden_dim,))
    gru_b_hh = take_f32((3 * hidden_dim,))
    head_w = take_f32((output_dim, hidden_dim))
    head_b = take_f32((output_dim,))

    if pos != len(blob):
        raise ValueError(f"Trailing bytes in model.bin: parsed {pos}, total {len(blob)}.")

    return {
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "num_components": num_components,
        "target_dim": target_dim,
        "output_dim": output_dim,
        "flags": flags,
        "scale_eps": float(scale_eps),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "continuous_mask": continuous_mask,
        "gru_weight_ih_l0": gru_w_ih,
        "gru_weight_hh_l0": gru_w_hh,
        "gru_bias_ih_l0": gru_b_ih,
        "gru_bias_hh_l0": gru_b_hh,
        "head_weight": head_w,
        "head_bias": head_b,
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    # Numerically stable softplus matching torch.nn.functional.softplus
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -80.0, 20.0)))).astype(np.float32)


def numpy_reference_step(
    parsed: dict[str, Any],
    raw_features: np.ndarray,
    hidden: np.ndarray,
) -> dict[str, np.ndarray]:
    """Explicit single-step standardization + PyTorch-formula GRU + MDN decode using only `model.bin`."""
    raw = np.asarray(raw_features, dtype=np.float32)
    h_prev = np.asarray(hidden, dtype=np.float32)
    h_dim = int(parsed["hidden_dim"])

    # 1. Feature standardization + invalid context segment zeroing
    x = raw.copy()
    cont = parsed["continuous_mask"]
    x[cont] = (x[cont] - parsed["feature_mean"][cont]) / parsed["feature_std"][cont]
    for s in range(NUM_CONTEXT_SEGMENTS):
        base = s * SEGMENT_STRIDE
        if raw[base + 4] <= 0.5:
            x[base : base + SEGMENT_STRIDE] = 0.0

    # 2. Single-layer GRU in PyTorch (reset, update, new) gate order with dual biases
    gi = parsed["gru_weight_ih_l0"] @ x + parsed["gru_bias_ih_l0"]
    gh = parsed["gru_weight_hh_l0"] @ h_prev + parsed["gru_bias_hh_l0"]

    i_r, i_z, i_n = gi[:h_dim], gi[h_dim : 2 * h_dim], gi[2 * h_dim :]
    h_r, h_z, h_n = gh[:h_dim], gh[h_dim : 2 * h_dim], gh[2 * h_dim :]

    r = _sigmoid(i_r + h_r)
    z = _sigmoid(i_z + h_z)
    n = np.tanh(i_n + r * h_n).astype(np.float32)
    h_next = ((1.0 - z) * n + z * h_prev).astype(np.float32)

    # 3. Linear MDN head
    mdn_raw = (parsed["head_weight"] @ h_next + parsed["head_bias"]).astype(np.float32)

    # 4. Decode K x [logit, mean[28], raw_scale[28]]
    k_num = int(parsed["num_components"])
    t_dim = int(parsed["target_dim"])
    stride = 1 + 2 * t_dim
    blocks = mdn_raw.reshape(k_num, stride)
    logits = blocks[:, 0]
    means = blocks[:, 1 : 1 + t_dim]
    raw_scales = blocks[:, 1 + t_dim :]

    shifted = logits - np.max(logits)
    exp_l = np.exp(shifted)
    probs = (exp_l / np.sum(exp_l)).astype(np.float32)
    scales = (_softplus(raw_scales) + np.float32(parsed["scale_eps"])).astype(np.float32)

    return {
        "standardized_features": x,
        "hidden_out": h_next,
        "mdn_raw": mdn_raw,
        "logits": logits,
        "probs": probs,
        "means": means,
        "scales": scales,
    }


def _build_synthetic_reference_sequences() -> list[tuple[str, np.ndarray]]:
    """Deterministic anonymous sequences covering missing context, reversals, and slider flags."""
    # Sequence 1: 4-step sequence with missing past context at step 0, sharp reversal at step 2, slider flags.
    seq_edge = np.zeros((4, INPUT_DIM), dtype=np.float32)

    # Step 0: first jump after rest (P-2, P-1 invalid = all 0; cur valid; P+1, P+2 valid)
    seq_edge[0] = np.array(
        [
            0.0, 0.0, 0.0, 0.0, 0.0,  # seg_m2 invalid
            0.0, 0.0, 0.0, 0.0, 0.0,  # seg_m1 invalid
            3.5, 0.0, 180.0, 3.5, 1.0,  # seg_cur
            -2.1, 1.8, 160.0, 2.7659, 1.0,  # seg_p1
            1.4, -2.5, 175.0, 2.8653, 1.0,  # seg_p2
            36.48, 600.0, 0.8, 0.6, 0.0, 1.0, (3.5 * 36.48) / 180.0,
        ],
        dtype=np.float32,
    )
    # Step 1: slider exit -> circle, full 5-segment context valid
    seq_edge[1] = np.array(
        [
            1.2, -0.8, 200.0, 1.4422, 1.0,
            2.4, 0.9, 180.0, 2.5632, 1.0,
            2.8, 0.0, 160.0, 2.8, 1.0,
            -2.7, 0.2, 150.0, 2.7074, 1.0,
            2.2, 1.1, 165.0, 2.4597, 1.0,
            36.48, 600.0, -0.6, 0.8, 1.0, 0.0, (2.8 * 36.48) / 160.0,
        ],
        dtype=np.float32,
    )
    # Step 2: sharp <20 deg reversal (prev points almost opposite to cur)
    seq_edge[2] = np.array(
        [
            -1.9, 0.5, 180.0, 1.9647, 1.0,
            -2.8, 0.15, 160.0, 2.8040, 1.0,
            4.2, 0.0, 145.0, 4.2, 1.0,
            3.1, -1.2, 155.0, 3.3242, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0,  # seg_p2 invalid
            36.48, 600.0, 0.96, -0.28, 0.0, 0.0, (4.2 * 36.48) / 145.0,
        ],
        dtype=np.float32,
    )
    # Step 3: final jump before break (P+1, P+2 invalid)
    seq_edge[3] = np.array(
        [
            -2.6, -0.4, 160.0, 2.6306, 1.0,
            3.9, 0.7, 145.0, 3.9623, 1.0,
            1.9, 0.0, 120.0, 1.9, 1.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            32.0, 450.0, -0.35, -0.9367, 0.0, 0.0, (1.9 * 32.0) / 120.0,
        ],
        dtype=np.float32,
    )

    return [("synthetic_edge_cases", seq_edge)]


def _collect_reference_sequences(
    dataset_dir: Path | None,
    split_path: Path | None,
    num_val_seqs: int,
    max_ref_steps: int,
) -> list[tuple[str, np.ndarray]]:
    refs = _build_synthetic_reference_sequences()
    if (
        dataset_dir is None
        or split_path is None
        or not dataset_dir.is_dir()
        or not (dataset_dir / "meta.json").is_file()
        or not split_path.is_file()
        or num_val_seqs <= 0
    ):
        return refs

    dataset = PreparedDataset(dataset_dir)
    split = BeatmapSplit.from_json(split_path, dataset.sequences)
    split.verify_disjoint()

    # Pick up to `num_val_seqs` diverse-length validation sequences anonymously (no score_id/map_key stored).
    candidates = sorted(split.val_sequences, key=lambda s: (-s.length, s.start_row))
    for idx, seq in enumerate(candidates[:num_val_seqs], start=1):
        take = min(seq.length, max_ref_steps)
        raw_feats, _, _ = dataset.read_slice(seq.start_row, take)
        refs.append((f"heldout_val_seq_{idx:02d}", raw_feats))
    return refs


def build_and_verify_reference_io(
    model: CursorTrajectoryModel,
    standardizer: FeatureStandardizer,
    parsed_bin: dict[str, Any],
    sequences: list[tuple[str, np.ndarray]],
) -> tuple[dict[str, Any], float]:
    """Generate step-by-step reference IO and verify binary NumPy math matches PyTorch."""
    model.eval()
    max_abs_diff = 0.0
    serialized_sequences: list[dict[str, Any]] = []

    with torch.no_grad():
        for name, raw_seq in sequences:
            std_seq = standardizer.transform(raw_seq)
            # Batch sequence forward pass in PyTorch for cross-check against step-by-step execution.
            pt_seq_raw, _ = model(torch.from_numpy(std_seq).unsqueeze(0))
            pt_seq_raw_np = pt_seq_raw[0].cpu().numpy()

            h_np = np.zeros((model.spec.hidden_dim,), dtype=np.float32)
            h_pt: torch.Tensor | None = None
            steps_out: list[dict[str, Any]] = []

            for t in range(raw_seq.shape[0]):
                np_step = numpy_reference_step(parsed_bin, raw_seq[t], h_np)
                h_np = np_step["hidden_out"]

                x_pt = torch.from_numpy(std_seq[t])
                raw_pt, h_pt = model.step(x_pt, h_pt)
                params_pt = decode_mdn(
                    raw_pt,
                    num_components=model.spec.num_components,
                    target_dim=model.spec.target_dim,
                    scale_eps=model.spec.scale_eps,
                )

                diffs = [
                    float(np.max(np.abs(np_step["standardized_features"] - std_seq[t]))),
                    float(np.max(np.abs(np_step["hidden_out"] - h_pt.cpu().numpy()))),
                    float(np.max(np.abs(np_step["mdn_raw"] - raw_pt.cpu().numpy()))),
                    float(np.max(np.abs(np_step["mdn_raw"] - pt_seq_raw_np[t]))),
                    float(np.max(np.abs(np_step["probs"] - params_pt.probs.cpu().numpy()))),
                    float(np.max(np.abs(np_step["means"] - params_pt.means.cpu().numpy()))),
                    float(np.max(np.abs(np_step["scales"] - params_pt.scales.cpu().numpy()))),
                ]
                step_max_diff = max(diffs)
                max_abs_diff = max(max_abs_diff, step_max_diff)
                if step_max_diff > EXPORT_TOLERANCE:
                    raise RuntimeError(
                        f"Cross-check failed on {name} step {t}: max_abs_diff={step_max_diff:.3e} > {EXPORT_TOLERANCE}"
                    )

                steps_out.append(
                    {
                        "step": t,
                        "raw_features": [float(v) for v in raw_seq[t]],
                        "standardized_features": [float(v) for v in np_step["standardized_features"]],
                        "hidden_out": [float(v) for v in np_step["hidden_out"]],
                        "mdn_raw": [float(v) for v in np_step["mdn_raw"]],
                        "logits": [float(v) for v in np_step["logits"]],
                        "probs": [float(v) for v in np_step["probs"]],
                        "means": [[float(v) for v in comp] for comp in np_step["means"]],
                        "scales": [[float(v) for v in comp] for comp in np_step["scales"]],
                    }
                )

            serialized_sequences.append(
                {
                    "name": name,
                    "length": int(raw_seq.shape[0]),
                    "initial_hidden": [0.0] * model.spec.hidden_dim,
                    "steps": steps_out,
                }
            )

    payload = {
        "schema_version": "v1",
        "model_format_version": MODEL_FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "scale_eps": float(model.spec.scale_eps),
        "tolerance_hint": EXPORT_TOLERANCE,
        "verified_max_abs_diff": max_abs_diff,
        "sequences": serialized_sequences,
    }
    return payload, max_abs_diff


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir
    ckpt_path = args.checkpoint or (run_dir / "best.pt")
    out_dir = args.out_dir or (run_dir / "export")
    split_path = args.split or (run_dir / "split.json")

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    standardizer = FeatureStandardizer.from_dict(checkpoint["standardizer"])

    model = CursorTrajectoryModel(spec)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    blob, layout_manifest, payload_crc32 = serialize_model_bin(model, standardizer)
    parsed_bin = load_model_bin(blob)

    ref_sequences = _collect_reference_sequences(
        args.dataset,
        split_path,
        num_val_seqs=args.num_val_seqs,
        max_ref_steps=args.max_ref_steps,
    )
    reference_io, max_abs_diff = build_and_verify_reference_io(
        model, standardizer, parsed_bin, ref_sequences
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_bin_path = out_dir / "model.bin"
    stats_path = out_dir / "feature_stats.json"
    meta_path = out_dir / "model_meta.json"
    ref_path = out_dir / "reference_io.json"

    model_bin_path.write_bytes(blob)
    standardizer.save_json(stats_path)
    ref_path.write_text(json.dumps(reference_io, indent=2) + "\n", encoding="utf-8")

    sha256 = hashlib.sha256(blob).hexdigest()
    raw_val_nll = checkpoint.get("val_weighted_nll")
    val_nll_json = float(raw_val_nll) if (raw_val_nll is not None and math.isfinite(float(raw_val_nll))) else None
    model_meta: dict[str, Any] = {
        "schema_version": "v1",
        "model_format_version": MODEL_FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "magic": MODEL_BIN_MAGIC.decode("ascii"),
        "endianness": "little",
        "dtype": "f32",
        "header_bytes": HEADER_BYTES,
        "total_bytes": len(blob),
        "payload_crc32_hex": f"{payload_crc32:08x}",
        "model_bin_sha256": sha256,
        "parameter_count": model.parameter_count(),
        "model_spec": spec.to_dict(),
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "checkpoint_val_weighted_nll": val_nll_json,
        "gru_contract": {
            "layers": 1,
            "gate_order": ["reset", "update", "new"],
            "dual_biases": True,
            "equations": [
                "r = sigmoid(W_ir @ x + b_ir + W_hr @ h + b_hr)",
                "z = sigmoid(W_iz @ x + b_iz + W_hz @ h + b_hz)",
                "n = tanh(W_in @ x + b_in + r * (W_hn @ h + b_hn))",
                "h_next = (1 - z) * n + z * h",
            ],
        },
        "mdn_contract": {
            "layout": "K x [logit, mean[28], raw_scale[28]]",
            "component_stride": spec.component_stride,
            "probs": "softmax(logits)",
            "scales": "softplus(raw_scale) + scale_eps",
            "scale_eps": float(spec.scale_eps),
            "target_points": "14 interior points [x1, y1, ..., x14, y14]; prepend (0,0) and append (1,0)",
            "world_restore": "pos = A + x * (B - A) + y * perp(B - A), time = t_A + (i / 15) * (t_B - t_A)",
        },
        "input_fields": [
            {"index": idx, "name": name, "kind": kind}
            for idx, (name, kind) in enumerate(EXPECTED_INPUT_FIELDS)
        ],
        "binary_layout": layout_manifest,
        "roundtrip_verification": {
            "reference_sequences": len(ref_sequences),
            "max_abs_diff_vs_pytorch": max_abs_diff,
            "tolerance": EXPORT_TOLERANCE,
            "passed": max_abs_diff <= EXPORT_TOLERANCE,
        },
    }
    meta_path.write_text(json.dumps(model_meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[export] Exported {model_bin_path.name} ({len(blob)} bytes, sha256={sha256[:12]}...) "
        f"| roundtrip max_abs_diff={max_abs_diff:.2e} <= {EXPORT_TOLERANCE:.0e} | out={out_dir}"
    )


if __name__ == "__main__":
    main()
