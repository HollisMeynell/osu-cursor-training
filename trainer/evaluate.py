"""Evaluate generated positions on complete held-out sequences in circle radii."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch

from dataset_v2 import DatasetV2
from model import load_best, sampling_args, sampling_options


def summarize(parts):
    values = np.concatenate(parts)
    result = {"points": len(values)}
    for key, column in zip(("human", "generated", "position_error"), values.T):
        result[key] = dict(median=float(np.median(column)), p90=float(np.quantile(column, .9)),
                           outside_one_radius=float(np.mean(column > 1)))
    return result


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(args.num_threads)
    net, ck = load_best(args.run_dir)
    sampling = sampling_options(args, ck)
    ds = DatasetV2(args.dataset / "dev")
    if ds.meta != ck["dev_meta"] or ds.meta["split"] != "validation":
        raise ValueError("validation data differs from training checkpoint")
    # Both streams are written in frozen score order. Skip event-only scores
    # without holding millions of nested event records in memory.
    wanted = {s["score_id"]: i for i, s in enumerate(ds.sequences)}
    stream = groupby((e for e in ds.events() if e["score_id"] in wanted),
                     key=lambda e: e["score_id"])
    current = None
    pending, records = next(stream, (None, ()))
    groups = defaultdict(list)
    for index, item in enumerate(ds):
        seq = item["sequence"]
        if current != seq["score_id"]:
            current = seq["score_id"]
            if pending is not None and wanted[pending] < wanted[current]:
                raise ValueError("sequence and event order differ")
            events = []
            if pending == current:
                events = list(records)
                pending, records = next(stream, (None, ()))
        features = item["features"]
        x = torch.tensor(features)[None]
        q = x[..., 3:27].reshape(1, -1, 4, 6)[..., :2]
        times = seq["start"] + np.cumsum(np.repeat(features[:, 0] / 4, 4), dtype=float)
        heads = np.array([e["time"] for e in events if e["kind"] != "Spinner"])
        indices = times.searchsorted(heads - .01)
        matched = (indices < len(times)) & (np.abs(times[indices.clip(max=len(times)-1)] - heads) <= .01)
        generated = net.generate(x, args.seed + index, note_indices=[indices[matched]], **sampling)
        pred = ((generated - q) / x[..., 1:2].unsqueeze(2))[0].numpy()
        true = item["target"]
        dist = np.stack([np.linalg.norm(v, axis=-1) for v in (true, pred, pred-true)], -1)
        dist = dist.reshape(-1, 3)
        valid = np.repeat(item["position_weight"] > 0, 4)
        groups["all"].append(dist[valid])

        def endpoint(t, key):
            i = times.searchsorted(t - .01)
            if i < len(times) and abs(times[i] - t) <= .01 and valid[i]:
                groups[key].append(dist[i:i+1])

        for event in events:
            t = event["time"]
            slider = event["slider"]
            if event["kind"] == "Circle":
                endpoint(t, "circle")
                continue
            endpoint(t, "slider_head")
            if slider is None:
                continue
            end = t + slider["duration"]
            endpoint(end, "slider_tail")
            a, b = times.searchsorted([t + .01, end - .01])
            if b > a:
                groups["slider_body"].append(dist[a:b][valid[a:b]])
            for k in range(1, slider["spans"]):
                endpoint(t + slider["duration"] * k / slider["spans"], "slider_repeat")

    report = dict(epoch=ck["epoch"], seed=args.seed, sampling=sampling, units="circle radius",
                  validation_loss=ck["validation"],
                  groups={k: summarize(v) for k, v in groups.items() if any(map(len, v))})
    out = args.out or args.run_dir / "eval_report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(f"Validation epoch {ck['epoch']} | {out}")
    for group, stats in report["groups"].items():
        print(f"{group}: n={stats['points']} median human={stats['human']['median']:.3f} "
              f"generated={stats['generated']['median']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=16)
    sampling_args(parser)
    evaluate(parser.parse_args())
