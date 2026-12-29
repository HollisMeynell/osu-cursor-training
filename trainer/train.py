"""Train continuous cursor residuals from prepared fit and dev sequences."""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# OpenMP can narrow the main thread's affinity during import.
AVAILABLE_CPUS = os.process_cpu_count() or 1
if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "16")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("OMP_PROC_BIND", "spread")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn

from dataset_v2 import DatasetV2
from model import (
    ARCHITECTURE,
    CTX_START,
    HALO,
    SLIDER_START,
    ResidualTrajectoryModel,
    geometry,
    loss,
    sampling_args,
    sampling_options,
    scene_weights,
)

DEFAULT_RUNS_ROOT = Path("runs")


def cpu_threads(value: str) -> int:
    if value.lower() == "all":
        return AVAILABLE_CPUS
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive thread count or 'all'")
    return count


def resolve_run_dir(run_dir: Path | None, run_name: str | None) -> Path:
    if run_dir is not None:
        return run_dir
    if run_name:
        return DEFAULT_RUNS_ROOT / run_name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return DEFAULT_RUNS_ROOT / f"run_{stamp}"


def slider_ranges(x, w, chunk):
    slider = x[:, SLIDER_START:]
    body = slider[:, 0] > 0
    linked = body[1:] & body[:-1] & (slider[1:, 3] == slider[:-1, 4])
    first = np.flatnonzero(body & ~np.r_[False, linked])
    last = np.flatnonzero(body & ~np.r_[linked, False])
    complete = ((slider[first, 3] == 0) & (slider[last, 4] == 1)
                & (first > 0) & (w[first - 1] > 0))
    return [(a // chunk, (b - a + 1).bit_length(), a, b)
            for a, b in zip(first[complete].tolist(), last[complete].tolist())]


class TrainingData:
    def __init__(self, ds, chunk):
        self.ds = ds
        self.meta = ds.meta
        self.sequences = ds.sequences
        n = len(ds.rows)
        self.features = np.empty((n, 65), dtype=np.float32)
        self.weights = np.empty(n, dtype=np.float32)
        self.sliders = []
        print(f'{self.meta["split"]}: caching geometry and weights '
              f'({(self.features.nbytes + self.weights.nbytes) / 2**30:.2f} GiB)', flush=True)
        for i, seq in enumerate(self.sequences):
            region = slice(seq["first"], seq["stop"])
            item = ds[i]
            x = geometry(torch.from_numpy(item["features"])[None])
            self.features[region] = x[0].numpy()
            w = item["position_weight"]
            self.weights[region] = w * scene_weights(x)[0].numpy()
            self.sliders.append(slider_ranges(self.features[region], w, chunk))

    def batch(self, indices):
        seqs = [self.sequences[i] for i in indices]
        width = max(s["stop"] - s["first"] for s in seqs)
        shape = len(indices), width
        x = np.zeros((*shape, 65), dtype=np.float32)
        y = np.zeros((*shape, 4, 2), dtype=np.float32)
        w = np.zeros(shape, dtype=np.float32)
        eff_w = np.zeros(shape, dtype=np.float32)
        v = np.zeros(shape, dtype=bool)
        notes = np.zeros(shape, dtype=bool)
        groups = {}
        for lane, (i, seq) in enumerate(zip(indices, seqs)):
            region = slice(seq["first"], seq["stop"])
            rows = self.ds.rows[region]
            dst = lane, slice(0, len(rows))
            x[dst] = self.features[region]
            y[dst] = rows[:, 29:37].reshape(-1, 4, 2)
            w[dst] = rows[:, 3]
            v[dst] = rows[:, 4]
            notes[dst] = self.ds.note_mask[region]
            eff_w[dst] = self.weights[region]
            for part, bucket, a, b in self.sliders[i]:
                groups.setdefault(part, {}).setdefault(bucket, []).append((lane, a, b))
        return (*map(torch.from_numpy, (x, y, w, v, notes, eff_w)), groups)


def batches(ds, shuffle, batch_size):
    # Group similar lengths. Each lane owns one sequence until its end.
    n = len(ds.sequences)
    order = torch.randperm(n).tolist() if shuffle else list(range(n))
    order.sort(key=lambda i: (ds.sequences[i]["stop"] - ds.sequences[i]["first"]) // 128)
    starts = list(range(0, len(order), batch_size))
    if shuffle:
        starts = [starts[j] for j in torch.randperm(len(starts)).tolist()]
    indices = (order[start:start + batch_size] for start in starts)
    with ThreadPoolExecutor(max_workers=1) as pool:
        yield from pool.map(ds.batch, indices, buffersize=1)


def slider_loss(net, x, y, groups):
    """Replay complete sliders with full bidirectional context, upweighting fast/buzz sliders."""
    total = x.new_zeros(())
    weight_sum = x.new_zeros(())
    for rows in groups.values():
        lane, first, last = torch.tensor(rows).T
        length = last - first + 1
        width = int(length.max())
        offsets = torch.arange(-HALO, width + HALO)
        idx = first[:, None] + offsets
        valid = (idx >= 0) & (idx < x.size(1))
        idx = idx.clamp(0, x.size(1) - 1)
        window = x[lane[:, None], idx] * valid.unsqueeze(-1)
        means, _, _, mode_logits, _ = net(window, start=HALO, length=width)
        target = y[lane[:, None], idx[:, HALO:HALO + width]]
        features = window[:, HALO:HALO + width]
        # Reconstruct positions relative to the head in circle radii.
        delta = features[..., 5:13].reshape(len(rows), width, 4, 2)
        ends = delta[:, :, -1]
        ref = delta + (ends.cumsum(1) - ends).unsqueeze(2)
        head = y[lane, first - 1, -1:]
        def path(residual):
            return torch.cat((head, (ref + residual).flatten(1, 2)), 1)
        q = path(target)
        mask = torch.arange(width * 4) < (length * 4)[:, None]
        step_mask = torch.arange(width) < length[:, None]
        dt = (features[..., 0] * 16).repeat_interleave(4, 1).clamp_min(1.)
        dq = q.diff(dim=1)
        vq = dq * (16 / dt).unsqueeze(-1)

        def error(a, b):
            return nn.functional.smooth_l1_loss(a, b, reduction="none", beta=.2).mean(-1)

        def average(values, valid):
            return (values * valid).sum(1) / valid.sum(1).clamp_min(1)

        def distance(d):
            return (d.norm(dim=-1) * mask).sum(1)

        progress = features[..., SLIDER_START + 4] * features[..., SLIDER_START + 2]
        knots = ((progress - progress.round()).abs() < 1e-4) & mask[:, 3::4]
        dist_q = distance(dq).log1p()
        elapsed = dt.cumsum(1)
        duration = (dt * mask).sum(1, keepdim=True)
        interior = mask & (elapsed > 40) & (elapsed < duration - 60)
        spans = features[:, 0, SLIDER_START + 2]
        ball_range_r = features[:, 0, CTX_START + 10]
        buzz = (spans >= 3) & (ball_range_r <= 1.6)
        true_speed = torch.log1p(vq.norm(dim=-1) / .08)
        true_offset = target.flatten(1, 2).norm(dim=-1)

        # Evaluate each trajectory mode independently so compact stationary sliders
        # and tracking sliders don't collapse into a half-moving average.
        per_mode = []
        for k in range(means.size(2)):
            pred_k = means[:, :, k]
            p = path(pred_k)
            dp = p.diff(dim=1)
            vp = dp * (16 / dt).unsqueeze(-1)
            position = average(error(p[:, 1:], q[:, 1:]), mask)
            speed = average(error(vp, vq), mask)
            turns = average(error(vp.diff(dim=1), vq.diff(dim=1)), mask[:, 1:])
            travel = (distance(dp).log1p() - dist_q).abs()
            endpoints = average(error(pred_k[:, :, -1], target[:, :, -1]), knots)
            # Match observed movement, including active tracking on short repeats.
            motion = nn.functional.smooth_l1_loss(torch.log1p(vp.norm(dim=-1) / .08),
                                                  true_speed, beta=.3, reduction='none')
            offset = nn.functional.smooth_l1_loss(pred_k.flatten(1, 2).norm(dim=-1),
                                                  true_offset, beta=.2, reduction='none')
            body = average(motion, interior) * (.2 + .6 * buzz.float()) + .3 * average(offset, interior)
            per_mode.append(position + .5 * speed + .25 * turns + .25 * travel + .5 * endpoints + body)
        per_mode = torch.stack(per_mode, dim=-1)  # [B_s, K]
        avg_logits = (mode_logits * step_mask.unsqueeze(-1)).sum(1) / step_mask.sum(1, keepdim=True).clamp_min(1)
        log_pi = nn.functional.log_softmax(avg_logits, dim=-1)
        per_slider = -torch.logsumexp(log_pi - per_mode, dim=-1)

        # Upweight fast tech sliders and compact buzz sliders.
        slider_speed = features[:, 0, CTX_START + 11]
        sw = (1.0
              + 0.6 * ((slider_speed - 1.2) / 2.0).clamp(0.0, 2.0)
              + ((ball_range_r > 0.0) & (ball_range_r <= 2.2)).float())
        total = total + (per_slider * sw).sum()
        weight_sum = weight_sum + sw.sum()
    return total / weight_sum.clamp_min(1.)


def epoch(net, data, args, opt=None):
    total = count = 0
    seen = 0
    start = last = time.monotonic()
    with torch.set_grad_enabled(opt is not None):
        for x, y, w, v, notes, eff_w, groups in batches(data, opt is not None, args.batch_size):
            seen += int(torch.count_nonzero(w))
            for a in range(0, x.size(1), args.seq_len):
                b = min(a + args.seq_len, x.size(1))
                weight = w[:, a:b].sum().item()
                if not weight:
                    continue
                lo = max(0, a - HALO)
                hi = min(x.size(1), b + HALO)
                params = net(x[:, lo:hi], start=a - lo, length=b - a)
                value = loss(params, y[:, a:b], w[:, a:b], v[:, a:b], notes[:, a:b], x[:, a:b],
                             eff_w=eff_w[:, a:b].contiguous())
                if a // args.seq_len in groups:
                    value = value + .4 * slider_loss(net, x, y, groups[a // args.seq_len])
                if opt:
                    opt.zero_grad()
                    value.backward()
                    if args.grad_clip > 0:
                        nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip, error_if_nonfinite=True)
                    opt.step()
                total += value.item() * weight
                count += weight
            now = time.monotonic()
            if now - last >= 15 or seen == data.meta["positions"]:
                print(f'{data.meta["split"]}: {seen:,}/{data.meta["positions"]:,} valid steps '
                      f'({seen / max(now-start, 1e-6):,.0f} steps/s)', flush=True)
                last = now
    if seen != data.meta["positions"] or not count:
        raise RuntimeError("Incomplete epoch or empty partition")
    return total / count


def epoch_lr(base_lr: float, epoch_idx: int, total_epochs: int) -> float:
    if total_epochs <= 1:
        return base_lr
    if epoch_idx == 0:
        return base_lr * 0.5
    progress = (epoch_idx - 1) / max(total_epochs - 2, 1)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"),
                        help="Root containing fit/ and dev/ continuous sequences")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--run-dir", "--out", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--num-threads", type=cpu_threads, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=0)
    sampling_args(parser)
    args = parser.parse_args()
    sampling = sampling_options(args)
    vars(args).update(sampling)
    if min(args.epochs, args.batch_size, args.seq_len) < 1:
        parser.error("epochs, batch size and sequence length must be positive")
    out = resolve_run_dir(args.run_dir, args.run_name)
    torch.set_num_threads(args.num_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    print(f"PyTorch threads: {torch.get_num_threads()}", flush=True)
    fit, validation = args.train or args.dataset / "fit", args.validation or args.dataset / "dev"
    for folder in (fit, validation):
        if not (folder / "meta.json").is_file():
            parser.error(f"Missing prepared data at {folder}. Run just prepare first.")
    train, dev = DatasetV2(fit, verify=False), DatasetV2(validation, verify=False)
    for ds in (train, dev):
        if not ds.meta.get("full"):
            raise ValueError(f"Expected full partition, got pilot data at {ds.root}")
        print(f'{ds.meta["split"]}: {ds.meta["scores"]:,} source replays, '
              f'{len(ds):,} sequences, {ds.meta["positions"]:,} valid steps', flush=True)
    if (train.meta["split"] != "train" or dev.meta["split"] != "validation"
            or train.meta["frozen"] != dev.meta["frozen"]
            or train.meta["step_ms"] != dev.meta["step_ms"]):
        raise ValueError("expected matching V2 train and validation splits")
    train = TrainingData(train, args.seq_len)
    dev = TrainingData(dev, args.seq_len)
    out.mkdir(exist_ok=True, parents=True)
    print("Training in", out, flush=True)
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    net = ResidualTrajectoryModel()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model {ARCHITECTURE}: {n_params:,} parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    stale = 0
    best = float("inf")
    for i in range(args.epochs):
        lr = epoch_lr(args.lr, i, args.epochs)
        for group in opt.param_groups:
            group["lr"] = lr
        print(f"Epoch {i+1}/{args.epochs} (lr={lr:.6f})", flush=True)
        tr = epoch(net, train, args, opt)
        val = epoch(net, dev, args)
        print(i+1, tr, val, flush=True)
        checkpoint = dict(model=net.state_dict(), epoch=i+1, validation=val, sampling=sampling,
                          train_meta=train.meta, dev_meta=dev.meta, seed=args.seed, architecture=ARCHITECTURE)
        torch.save(checkpoint, out / "last.pt")
        with (out / "metrics.jsonl").open("a") as log:
            print(json.dumps(dict(epoch=i+1, lr=lr, train_loss=tr, validation_loss=val)), file=log)
        if val < best:
            stale = 0
            best = val
            torch.save(checkpoint, out / "best.pt")
        else:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                break
