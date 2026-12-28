"""Motion-statistics evaluation against held-out human replays (stage C3)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dataset import (
    BeatmapSplit,
    FeatureStandardizer,
    INPUT_DIM,
    PreparedDataset,
    TARGET_DIM,
)
from model import (
    CursorTrajectoryModel,
    ModelSpec,
    decode_mdn,
    mdn_nll_loss,
    select_component_mean,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "dataset"

# Feature indices matching prepare/src/features.rs
IDX_SEG_M1_DX = 5
IDX_SEG_M1_LEN = 8
IDX_SEG_M1_VALID = 9
IDX_SEG_CUR_DT_MS = 12
IDX_SEG_CUR_LEN = 13
IDX_CIRCLE_RADIUS = 25
IDX_DIR_X = 27
IDX_DIR_Y = 28
IDX_SPEED = 31


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained GRU + MDN motion statistics on held-out validation beatmaps."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training run directory containing best.pt and split.json.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (defaults to <run-dir>/best.pt).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to prepared dataset directory.",
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=None,
        help="Beatmap split JSON path (defaults to <run-dir>/split.json).",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("sample", "argmax"),
        default="sample",
        help="MDN component selection mode: 'sample' (1 draw per segment, fixed seed) or 'argmax'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic MDN component sampling.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output evaluation report JSON path (defaults to <run-dir>/eval_report.json).",
    )
    return parser.parse_args()


def _reconstruct_norm_points(targets: np.ndarray) -> np.ndarray:
    """Convert `[N, 28]` interior normalized coordinates into full `[N, 16, 2]` with `(0,0)` and `(1,0)`."""
    n = targets.shape[0]
    pts = np.zeros((n, 16, 2), dtype=np.float64)
    pts[:, 1:15, :] = targets.reshape(n, 14, 2).astype(np.float64)
    pts[:, 15, 0] = 1.0
    pts[:, 15, 1] = 0.0
    return pts


def _compute_motion_metrics(
    targets: np.ndarray,
    raw_features: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-segment motion metrics for a single contiguous sequence `[L, 28]`."""
    pts = _reconstruct_norm_points(targets)  # [L, 16, 2]
    steps = pts[:, 1:, :] - pts[:, :-1, :]  # [L, 15, 2]
    step_dists = np.linalg.norm(steps, axis=-1)  # [L, 15]
    mean_step = np.maximum(step_dists.mean(axis=-1), 1e-8)

    # 1. Peak velocity normalized time in [0, 1]
    peak_idx = np.argmax(step_dists, axis=-1)
    peak_speed_t = (peak_idx.astype(np.float64) + 0.5) / 15.0

    # 2. Max lateral offset ratio |y| relative to endpoint span
    abs_y = np.abs(pts[:, 1:15, 1])
    max_lateral_offset = abs_y.max(axis=-1)
    late_lateral_offset = np.abs(pts[:, 11:15, 1]).max(axis=-1)
    exceeds_5pct_lateral = (max_lateral_offset > 0.05).astype(np.float64)

    # 3. Start hesitation & terminal dwell (relative to segment average speed)
    start_lag_ratio = step_dists[:, :2].mean(axis=-1) / mean_step
    end_dwell_ratio = step_dists[:, 12:].mean(axis=-1) / mean_step
    final_step_ratio = step_dists[:, 14] / mean_step

    # 4. Overshoot (x > 1) and backward start (x < 0)
    x_interior = pts[:, 1:15, 0]
    overshoot = np.maximum(0.0, x_interior.max(axis=-1) - 1.0)
    overshoot_flag = (x_interior.max(axis=-1) > 1.0).astype(np.float64)
    backstep = np.maximum(0.0, -x_interior.min(axis=-1))
    backstep_flag = (x_interior.min(axis=-1) < 0.0).astype(np.float64)

    # 5. Normalized acceleration magnitude (2nd finite difference along 16 equal-time points)
    second_diff = pts[:, 2:, :] - 2.0 * pts[:, 1:-1, :] + pts[:, :-2, :]  # [L, 14, 2]
    accel_mag = np.linalg.norm(second_diff, axis=-1)  # [L, 14]
    mean_abs_accel = accel_mag.mean(axis=-1)
    peak_accel = accel_mag.max(axis=-1)

    # 6. Inter-segment velocity change in osu! playfield units (px / real ms)
    dt_ms = np.maximum(raw_features[:, IDX_SEG_CUR_DT_MS].astype(np.float64), 1e-6)
    dist_px = np.maximum(
        raw_features[:, IDX_SEG_CUR_LEN].astype(np.float64)
        * raw_features[:, IDX_CIRCLE_RADIUS].astype(np.float64),
        1e-6,
    )
    dir_x = raw_features[:, IDX_DIR_X].astype(np.float64)
    dir_y = raw_features[:, IDX_DIR_Y].astype(np.float64)
    # Local step in (e, n) scaled by dist_px / (dt_ms / 15) gives playfield velocity (px/ms).
    vel_scale = (dist_px * 15.0) / dt_ms
    entry_local = steps[:, 0, :] * vel_scale[:, None]
    exit_local = steps[:, 14, :] * vel_scale[:, None]

    entry_world_x = entry_local[:, 0] * dir_x - entry_local[:, 1] * dir_y
    entry_world_y = entry_local[:, 0] * dir_y + entry_local[:, 1] * dir_x
    exit_world_x = exit_local[:, 0] * dir_x - exit_local[:, 1] * dir_y
    exit_world_y = exit_local[:, 0] * dir_y + exit_local[:, 1] * dir_x

    inter_seg_vel_change = np.full(targets.shape[0], np.nan, dtype=np.float64)
    if targets.shape[0] > 1:
        dvx = entry_world_x[1:] - exit_world_x[:-1]
        dvy = entry_world_y[1:] - exit_world_y[:-1]
        inter_seg_vel_change[1:] = np.hypot(dvx, dvy)

    return {
        "peak_speed_t": peak_speed_t,
        "max_lateral_offset": max_lateral_offset,
        "late_lateral_offset": late_lateral_offset,
        "exceeds_5pct_lateral": exceeds_5pct_lateral,
        "start_lag_ratio": start_lag_ratio,
        "end_dwell_ratio": end_dwell_ratio,
        "final_step_ratio": final_step_ratio,
        "overshoot": overshoot,
        "overshoot_flag": overshoot_flag,
        "backstep": backstep,
        "backstep_flag": backstep_flag,
        "mean_abs_accel": mean_abs_accel,
        "peak_accel": peak_accel,
        "inter_seg_vel_change_px_per_ms": inter_seg_vel_change,
    }


def _distance_bucket(r_units: float) -> str:
    if r_units < 1.0:
        return "01_<1R"
    if r_units < 2.0:
        return "02_1-2R"
    if r_units < 4.0:
        return "03_2-4R"
    if r_units < 6.0:
        return "04_4-6R"
    return "05_>=6R"


def _turn_angle_deg(raw_row: np.ndarray) -> float | None:
    """Interior angle in [0, 180] deg between (P_prev - A) and (B - A), matching prepare/src/segments.rs."""
    if raw_row[IDX_SEG_M1_VALID] <= 0.5:
        return None
    len_prev = float(raw_row[IDX_SEG_M1_LEN])
    if len_prev <= 1e-6:
        return None
    cos_theta = float(np.clip(-float(raw_row[IDX_SEG_M1_DX]) / len_prev, -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def _turn_angle_bucket(deg: float | None) -> str:
    if deg is None:
        return "00_no_prev"
    if deg < 20.0:
        return "01_<20deg_reversal"
    if deg < 60.0:
        return "02_20-60deg"
    if deg < 120.0:
        return "03_60-120deg"
    if deg < 160.0:
        return "04_120-160deg"
    return "05_160-180deg_straight"


def _speed_bucket(speed_px_per_ms: float) -> str:
    if speed_px_per_ms < 0.5:
        return "01_<0.5px/ms"
    if speed_px_per_ms < 1.0:
        return "02_0.5-1.0px/ms"
    if speed_px_per_ms < 1.5:
        return "03_1.0-1.5px/ms"
    if speed_px_per_ms < 2.5:
        return "04_1.5-2.5px/ms"
    return "05_>=2.5px/ms"


def _cs_bucket(circle_radius: float) -> str:
    # Standard osu! radius formula: R = 54.4 - 4.48 * CS
    cs = (54.4 - circle_radius) / 4.48
    if cs < 3.0:
        return "01_CS<3"
    if cs < 4.0:
        return "02_CS3-4"
    if cs < 5.0:
        return "03_CS4-5"
    if cs < 6.0:
        return "04_CS5-6"
    return "05_CS>=6"


METRIC_KEYS: tuple[str, ...] = (
    "peak_speed_t",
    "max_lateral_offset",
    "late_lateral_offset",
    "exceeds_5pct_lateral",
    "start_lag_ratio",
    "end_dwell_ratio",
    "final_step_ratio",
    "overshoot",
    "overshoot_flag",
    "backstep",
    "backstep_flag",
    "mean_abs_accel",
    "peak_accel",
    "inter_seg_vel_change_px_per_ms",
)


@dataclass
class _BucketAccumulator:
    count: int = 0
    human_sums: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in METRIC_KEYS})
    human_counts: dict[str, int] = field(default_factory=lambda: {k: 0 for k in METRIC_KEYS})
    neural_sums: dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in METRIC_KEYS})
    neural_counts: dict[str, int] = field(default_factory=lambda: {k: 0 for k in METRIC_KEYS})

    def add_row(
        self,
        human_metrics: dict[str, np.ndarray],
        neural_metrics: dict[str, np.ndarray],
        idx: int,
    ) -> None:
        self.count += 1
        for k in METRIC_KEYS:
            hv = float(human_metrics[k][idx])
            if math.isfinite(hv):
                self.human_sums[k] += hv
                self.human_counts[k] += 1
            nv = float(neural_metrics[k][idx])
            if math.isfinite(nv):
                self.neural_sums[k] += nv
                self.neural_counts[k] += 1

    def finalize(self) -> dict[str, Any]:
        human_out: dict[str, float | None] = {}
        neural_out: dict[str, float | None] = {}
        diff_out: dict[str, float | None] = {}
        for k in METRIC_KEYS:
            hc = self.human_counts[k]
            nc = self.neural_counts[k]
            hv = (self.human_sums[k] / hc) if hc > 0 else None
            nv = (self.neural_sums[k] / nc) if nc > 0 else None
            human_out[k] = hv
            neural_out[k] = nv
            diff_out[k] = (nv - hv) if (hv is not None and nv is not None) else None
        return {
            "count": self.count,
            "human": human_out,
            "neural": neural_out,
            "delta_neural_minus_human": diff_out,
        }


def _finalize_group(buckets: dict[str, _BucketAccumulator]) -> dict[str, Any]:
    return {name: buckets[name].finalize() for name in sorted(buckets.keys())}


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir
    ckpt_path = args.checkpoint or (run_dir / "best.pt")
    split_path = args.split or (run_dir / "split.json")
    out_path = args.out or (run_dir / "eval_report.json")

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    standardizer = FeatureStandardizer.from_dict(checkpoint["standardizer"])

    model = CursorTrajectoryModel(spec)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = PreparedDataset(args.dataset)
    split = BeatmapSplit.from_json(split_path, dataset.sequences)
    split.verify_disjoint()

    if not split.val_sequences:
        raise ValueError("Validation split contains zero sequences.")

    sample_gen = torch.Generator()
    sample_gen.manual_seed(args.seed)

    overall = _BucketAccumulator()
    by_distance: dict[str, _BucketAccumulator] = {}
    by_turn_angle: dict[str, _BucketAccumulator] = {}
    by_speed: dict[str, _BucketAccumulator] = {}
    by_cs: dict[str, _BucketAccumulator] = {}
    sharp_reversals = _BucketAccumulator()
    normal_jumps = _BucketAccumulator()

    total_weighted_nll_sum = 0.0
    total_eff_weight = 0.0
    total_unweighted_nll_sum = 0.0
    total_entropy_sum = 0.0
    total_steps = 0
    non_finite_outputs = 0
    chosen_comp_counts = np.zeros(spec.num_components, dtype=np.int64)

    with torch.no_grad():
        for seq in split.val_sequences:
            raw_feats, targets_np, weights_np = dataset.read_slice(seq.start_row, seq.length)
            std_feats = standardizer.transform(raw_feats)

            x_t = torch.from_numpy(std_feats).unsqueeze(0)  # [1, L, 32]
            y_t = torch.from_numpy(targets_np).unsqueeze(0)  # [1, L, 28]
            w_t = torch.from_numpy(weights_np).unsqueeze(0)  # [1, L]
            m_t = torch.ones((1, seq.length), dtype=torch.float32)

            raw_out, _ = model(x_t)
            if not bool(torch.isfinite(raw_out).all().item()):
                non_finite_outputs += int((~torch.isfinite(raw_out)).any(dim=-1).sum().item())
                continue

            loss_bd = mdn_nll_loss(
                raw_out,
                y_t,
                w_t,
                m_t,
                num_components=spec.num_components,
                target_dim=spec.target_dim,
                scale_eps=spec.scale_eps,
                smoothness_weight=0.0,
            )
            params = decode_mdn(
                raw_out,
                num_components=spec.num_components,
                target_dim=spec.target_dim,
                scale_eps=spec.scale_eps,
            )
            entropy = -(params.probs * params.log_probs).sum(dim=-1)  # [1, L]

            chosen_mean, chosen_idx = select_component_mean(
                raw_out,
                mode=args.sample_mode,
                generator=sample_gen,
                num_components=spec.num_components,
                target_dim=spec.target_dim,
                scale_eps=spec.scale_eps,
            )

            eff_w = float(np.maximum(weights_np, 0.0).sum())
            total_eff_weight += eff_w
            total_steps += seq.length
            total_weighted_nll_sum += float(loss_bd.weighted_nll.item()) * eff_w
            total_unweighted_nll_sum += float(loss_bd.unweighted_nll.item()) * seq.length
            total_entropy_sum += float(entropy.sum().item())

            chosen_np = chosen_idx[0].cpu().numpy()
            for k in range(spec.num_components):
                chosen_comp_counts[k] += int((chosen_np == k).sum())

            pred_targets_np = chosen_mean[0].cpu().numpy()
            human_metrics = _compute_motion_metrics(targets_np, raw_feats)
            neural_metrics = _compute_motion_metrics(pred_targets_np, raw_feats)

            for i in range(seq.length):
                row = raw_feats[i]
                r_units = float(row[IDX_SEG_CUR_LEN])
                deg = _turn_angle_deg(row)
                speed = float(row[IDX_SPEED])
                radius = float(row[IDX_CIRCLE_RADIUS])

                overall.add_row(human_metrics, neural_metrics, i)
                by_distance.setdefault(_distance_bucket(r_units), _BucketAccumulator()).add_row(
                    human_metrics, neural_metrics, i
                )
                by_turn_angle.setdefault(_turn_angle_bucket(deg), _BucketAccumulator()).add_row(
                    human_metrics, neural_metrics, i
                )
                by_speed.setdefault(_speed_bucket(speed), _BucketAccumulator()).add_row(
                    human_metrics, neural_metrics, i
                )
                by_cs.setdefault(_cs_bucket(radius), _BucketAccumulator()).add_row(
                    human_metrics, neural_metrics, i
                )

                if deg is not None and deg < 20.0:
                    sharp_reversals.add_row(human_metrics, neural_metrics, i)
                if r_units >= 2.0:
                    normal_jumps.add_row(human_metrics, neural_metrics, i)

    report: dict[str, Any] = {
        "schema_version": "v1",
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "model_spec": spec.to_dict(),
        "validation_scope": {
            "val_maps": len(split.val_map_keys),
            "val_sequences": len(split.val_sequences),
            "val_segments_evaluated": total_steps,
            "non_finite_output_steps": non_finite_outputs,
            "all_outputs_finite": non_finite_outputs == 0,
        },
        "likelihood_metrics": {
            "val_weighted_nll": total_weighted_nll_sum / max(total_eff_weight, 1e-8),
            "val_unweighted_nll": total_unweighted_nll_sum / max(total_steps, 1),
            "mean_mixture_entropy": total_entropy_sum / max(total_steps, 1),
            "component_selection_ratio": [
                float(chosen_comp_counts[k]) / max(total_steps, 1)
                for k in range(spec.num_components)
            ],
        },
        "overall_motion": overall.finalize(),
        "focused_checks": {
            "sharp_reversals_lt_20deg": sharp_reversals.finalize(),
            "normal_jumps_ge_2R": normal_jumps.finalize(),
        },
        "grouped_motion": {
            "by_distance": _finalize_group(by_distance),
            "by_turn_angle": _finalize_group(by_turn_angle),
            "by_speed": _finalize_group(by_speed),
            "by_cs": _finalize_group(by_cs),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ov = report["overall_motion"]
    hum = ov["human"]
    neu = ov["neural"]
    print(
        f"[eval] Evaluated {total_steps} val segments across {len(split.val_map_keys)} held-out maps "
        f"(mode={args.sample_mode}, seed={args.seed})"
    )
    print(
        f"[eval] val_weighted_nll={report['likelihood_metrics']['val_weighted_nll']:.4f} | "
        f"entropy={report['likelihood_metrics']['mean_mixture_entropy']:.4f} | "
        f"all_finite={report['validation_scope']['all_outputs_finite']}"
    )
    print(
        f"[eval] Overall Human vs Neural: "
        f"peak_t={hum['peak_speed_t']:.3f}/{neu['peak_speed_t']:.3f} | "
        f"max_lat={hum['max_lateral_offset']:.4f}/{neu['max_lateral_offset']:.4f} | "
        f"end_dwell={hum['end_dwell_ratio']:.3f}/{neu['end_dwell_ratio']:.3f} | "
        f"overshoot_rate={hum['overshoot_flag']:.3f}/{neu['overshoot_flag']:.3f}"
    )
    print(f"[eval] Report saved to {out_path}")


if __name__ == "__main__":
    main()
