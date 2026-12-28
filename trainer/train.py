"""CPU training entry point for the neural cursor trajectory model (stage C2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (
    BeatmapSplit,
    FeatureStandardizer,
    PaddedSequenceBatch,
    PreparedDataset,
    SequenceChunkDataset,
    split_by_map_key,
)
from model import (
    CursorTrajectoryModel,
    DEFAULT_SCALE_EPS,
    HIDDEN_DIM,
    ModelSpec,
    NUM_COMPONENTS,
    mdn_nll_loss,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "dataset"
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs"


def cpu_threads(value: str) -> int:
    if value.lower() == "all":
        return os.process_cpu_count() or 1
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive thread count or 'all'")
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train single-layer GRU + 3-component MDN on CPU from Rust prepare v1 dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to prepared dataset directory containing samples.bin, weights.bin, sequences.jsonl, meta.json.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output directory for checkpoints, stats, split, and metrics (default: runs/run_<UTC timestamp>).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run folder name under runs/ when --run-dir is not set.",
    )
    parser.add_argument("--seq-len", type=int, default=32, help="Max contiguous sequence chunk length.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size in sequence chunks.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Adam weight decay.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm (<=0 disables).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Target validation row ratio by map_key.")
    parser.add_argument("--scale-eps", type=float, default=DEFAULT_SCALE_EPS, help="Positive floor added to MDN std.")
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.0,
        help="Optional 2nd-difference smoothness regularization weight (default: 0.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split, shuffling, and init.")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Early stopping patience on validation weighted NLL (0 disables early stopping).",
    )
    parser.add_argument(
        "--num-threads",
        type=cpu_threads,
        default=None,
        help="Threads for feature statistics and PyTorch (positive integer or 'all'). "
             "Default: all available CPUs for statistics, PyTorch default for training.",
    )
    return parser.parse_args()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_run_dir(run_dir: Path | None, run_name: str | None) -> Path:
    if run_dir is not None:
        return run_dir
    if run_name:
        return DEFAULT_RUNS_ROOT / run_name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RUNS_ROOT / f"run_{stamp}"


def run_epoch(
    model: CursorTrajectoryModel,
    loader: DataLoader[PaddedSequenceBatch],
    optimizer: torch.optim.Optimizer | None,
    *,
    scale_eps: float,
    smoothness_weight: float,
    grad_clip: float,
    device: torch.device,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)

    total_weighted_nll_sum = 0.0
    total_eff_weight = 0.0
    total_unweighted_nll_sum = 0.0
    total_smooth_sum = 0.0
    total_mse_sum = 0.0
    total_steps = 0
    comp_counts = torch.zeros(model.spec.num_components, dtype=torch.int64)

    t0 = time.perf_counter()
    last_report = t0
    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for batch_index, batch in enumerate(loader, 1):
            features = batch.features.to(device)
            targets = batch.targets.to(device)
            weights = batch.weights.to(device)
            mask = batch.mask.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            raw, _ = model(features)
            breakdown = mdn_nll_loss(
                raw,
                targets,
                weights,
                mask,
                num_components=model.spec.num_components,
                target_dim=model.spec.target_dim,
                scale_eps=scale_eps,
                smoothness_weight=smoothness_weight,
            )

            loss_val = float(breakdown.total_loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"Non-finite loss encountered during {'train' if is_train else 'val'}: {loss_val}"
                )

            if is_train:
                breakdown.total_loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

            eff_w = float((weights.clamp_min(0.0) * (mask > 0.5).to(weights.dtype)).sum().item())
            steps = breakdown.valid_steps
            total_eff_weight += eff_w
            total_steps += steps
            total_weighted_nll_sum += float(breakdown.weighted_nll.item()) * eff_w
            total_unweighted_nll_sum += float(breakdown.unweighted_nll.item()) * steps
            total_smooth_sum += float(breakdown.smoothness_loss.item()) * eff_w
            total_mse_sum += float(breakdown.top1_mse.item()) * steps
            comp_counts += breakdown.component_counts.cpu()
            now = time.perf_counter()
            if now - last_report >= 30:
                phase = "train" if is_train else "val"
                print(f"[{phase}] Batch {batch_index}/{len(loader)} | "
                      f"{total_steps / (now - t0):.0f} seg/s", flush=True)
                last_report = now

    elapsed_sec = max(time.perf_counter() - t0, 1e-9)
    weighted_nll = total_weighted_nll_sum / max(total_eff_weight, 1e-8)
    unweighted_nll = total_unweighted_nll_sum / max(total_steps, 1)
    smooth_loss = total_smooth_sum / max(total_eff_weight, 1e-8)
    top1_mse = total_mse_sum / max(total_steps, 1)
    comp_usage = [
        float(comp_counts[k].item()) / max(total_steps, 1)
        for k in range(model.spec.num_components)
    ]

    return {
        "weighted_nll": weighted_nll,
        "unweighted_nll": unweighted_nll,
        "smoothness_loss": smooth_loss,
        "total_loss": weighted_nll + smoothness_weight * smooth_loss,
        "top1_mse": top1_mse,
        "segments": total_steps,
        "elapsed_sec": elapsed_sec,
        "segments_per_sec": total_steps / elapsed_sec,
        "component_usage": comp_usage,
    }


def save_checkpoint(
    path: Path,
    model: CursorTrajectoryModel,
    standardizer: FeatureStandardizer,
    config: dict[str, Any],
    epoch: int,
    val_metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_version": "v1",
            "epoch": epoch,
            "val_weighted_nll": float(val_metrics["weighted_nll"]),
            "val_unweighted_nll": float(val_metrics["unweighted_nll"]),
            "model_spec": model.spec.to_dict(),
            "model_state_dict": model.state_dict(),
            "standardizer": standardizer.to_dict(),
            "train_config": config,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}.")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}.")
    if args.seq_len <= 0:
        raise ValueError(f"--seq-len must be positive, got {args.seq_len}.")
    if args.lr <= 0.0:
        raise ValueError(f"--lr must be positive, got {args.lr}.")

    if args.num_threads is not None:
        torch.set_num_threads(args.num_threads)

    set_deterministic_seed(args.seed)
    device = torch.device("cpu")

    run_dir = resolve_run_dir(args.run_dir, args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] Loading dataset from {args.dataset} ...")
    dataset = PreparedDataset(args.dataset)
    split: BeatmapSplit = split_by_map_key(
        dataset.sequences,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    split.verify_disjoint()
    split.save_json(run_dir / "split.json")

    print(
        f"[train] Beatmap split: train={len(split.train_map_keys)} maps / "
        f"{len(split.train_sequences)} seqs / {split.train_rows} segs | "
        f"val={len(split.val_map_keys)} maps / {len(split.val_sequences)} seqs / {split.val_rows} segs"
    )

    fit_workers = args.num_threads or os.process_cpu_count() or 1
    print(f"[train] Fitting feature statistics | workers={fit_workers} | "
          f"PyTorch threads={torch.get_num_threads()}", flush=True)
    fit_start = last_report = time.perf_counter()

    def report_fit(completed: int, total: int) -> None:
        nonlocal last_report
        now = time.perf_counter()
        if now - last_report >= 5 or completed == total:
            print(f"[train] Feature statistics: {completed}/{total} blocks "
                  f"({completed / total:.0%}) | {now - fit_start:.1f}s", flush=True)
            last_report = now

    standardizer = FeatureStandardizer.fit(
        dataset, split.train_sequences, workers=fit_workers, progress=report_fit
    )
    standardizer.save_json(run_dir / "feature_stats.json")

    train_ds = SequenceChunkDataset(dataset, split.train_sequences, standardizer, seq_len=args.seq_len)
    val_ds = SequenceChunkDataset(dataset, split.val_sequences, standardizer, seq_len=args.seq_len)

    shuffle_gen = torch.Generator()
    shuffle_gen.manual_seed(args.seed)

    train_loader: DataLoader[PaddedSequenceBatch] = DataLoader(
        train_ds.chunks,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=train_ds.collate_chunks,
        generator=shuffle_gen,
        num_workers=0,
    )
    val_loader: DataLoader[PaddedSequenceBatch] = DataLoader(
        val_ds.chunks,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=val_ds.collate_chunks,
        num_workers=0,
    )

    spec = ModelSpec(
        hidden_dim=HIDDEN_DIM,
        num_components=NUM_COMPONENTS,
        scale_eps=args.scale_eps,
    )
    model = CursorTrajectoryModel(spec).to(device)
    param_count = model.parameter_count()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    config: dict[str, Any] = {
        "schema_version": "v1",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "feature_stats_workers": fit_workers,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "dataset_format_version": dataset.meta.get("dataset_format_version"),
        "feature_version": dataset.meta.get("feature_version"),
        "dataset_sample_count": dataset.sample_count,
        "dataset_sequence_count": len(dataset.sequences),
        "hyperparams": {
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "val_ratio": args.val_ratio,
            "scale_eps": args.scale_eps,
            "smoothness_weight": args.smoothness_weight,
            "seed": args.seed,
            "patience": args.patience,
        },
        "model_spec": spec.to_dict(),
        "parameter_count": param_count,
        "fp32_weight_bytes": param_count * 4,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(
        f"[train] Model: GRU({spec.input_dim},{spec.hidden_dim}) -> Linear({spec.hidden_dim},{spec.output_dim}) "
        f"| params={param_count} ({param_count * 4 / 1024:.2f} KiB FP32) | threads={torch.get_num_threads()}"
    )

    metrics_path = run_dir / "metrics.jsonl"
    best_val_nll = math.inf
    best_epoch = 0
    epochs_without_improve = 0
    epoch1_train_sps = 0.0
    total_start = time.perf_counter()

    with metrics_path.open("w", encoding="utf-8") as metrics_fh:
        for epoch in range(1, args.epochs + 1):
            train_m = run_epoch(
                model,
                train_loader,
                optimizer,
                scale_eps=args.scale_eps,
                smoothness_weight=args.smoothness_weight,
                grad_clip=args.grad_clip,
                device=device,
            )
            val_m = run_epoch(
                model,
                val_loader,
                None,
                scale_eps=args.scale_eps,
                smoothness_weight=args.smoothness_weight,
                grad_clip=0.0,
                device=device,
            )

            if epoch == 1:
                epoch1_train_sps = train_m["segments_per_sec"]

            improved = val_m["weighted_nll"] < best_val_nll
            if improved:
                best_val_nll = val_m["weighted_nll"]
                best_epoch = epoch
                epochs_without_improve = 0
                save_checkpoint(run_dir / "best.pt", model, standardizer, config, epoch, val_m)
            else:
                epochs_without_improve += 1

            save_checkpoint(run_dir / "last.pt", model, standardizer, config, epoch, val_m)

            record = {
                "epoch": epoch,
                "improved": improved,
                "train": train_m,
                "val": val_m,
            }
            metrics_fh.write(json.dumps(record) + "\n")
            metrics_fh.flush()

            usage_str = "/".join(f"{u:.2f}" for u in val_m["component_usage"])
            star = " *best*" if improved else ""
            print(
                f"[epoch {epoch:02d}/{args.epochs:02d}] "
                f"train_nll={train_m['weighted_nll']:.4f} ({train_m['segments_per_sec']:.0f} seg/s) | "
                f"val_nll={val_m['weighted_nll']:.4f} val_mse={val_m['top1_mse']:.5f} "
                f"comp=[{usage_str}]{star}"
            )

            if args.patience > 0 and epochs_without_improve >= args.patience:
                print(f"[train] Early stopping triggered after {args.patience} epochs without improvement.")
                break

    total_elapsed = time.perf_counter() - total_start
    summary = {
        "schema_version": "v1",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_sec": total_elapsed,
        "epoch1_train_segments_per_sec": epoch1_train_sps,
        "best_epoch": best_epoch,
        "best_val_weighted_nll": best_val_nll,
        "train_rows": split.train_rows,
        "val_rows": split.val_rows,
        "train_maps": len(split.train_map_keys),
        "val_maps": len(split.val_map_keys),
        "parameter_count": param_count,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[train] Finished in {total_elapsed:.2f}s | epoch1_throughput={epoch1_train_sps:.0f} seg/s | "
        f"best_epoch={best_epoch} best_val_nll={best_val_nll:.4f} | artifacts={run_dir}"
    )


if __name__ == "__main__":
    main()
