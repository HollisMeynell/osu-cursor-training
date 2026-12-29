import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from dataset import FeatureStandardizer
from model import CursorTrajectoryModel, ModelSpec, select_component_mean


@torch.inference_mode()
def predict(checkpoint, segments, mode, seed):
    spec = ModelSpec.from_dict(checkpoint["model_spec"])
    model = CursorTrajectoryModel(spec)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    standardizer = FeatureStandardizer.from_dict(checkpoint["standardizer"])
    raw = np.asarray([s["features"] for s in segments], dtype=np.float32)
    inputs = torch.from_numpy(standardizer.transform(raw))
    boundaries = [i for i, s in enumerate(segments) if i and s["reset"]]
    outputs = [model(x.unsqueeze(0))[0] for x in torch.tensor_split(inputs, boundaries)]
    means, _ = select_component_mean(
        torch.cat(outputs, dim=1), mode=mode, generator=torch.Generator().manual_seed(seed),
        num_components=spec.num_components, target_dim=spec.target_dim, scale_eps=spec.scale_eps,
    )
    paths = []
    for s, points in zip(segments, means.numpy().reshape(-1, 14, 2), strict=True):
        start, end = s["start"], s["end"]
        dx, dy = np.subtract(end, start)
        interior = start + points @ np.array([[dx, dy], [-dy, dx]])
        paths.append([s["start_ms"], s["end_ms"], [start, *interior.tolist(), end]])
    return paths


def main():
    parser = argparse.ArgumentParser(description="Export Standard NoMod cursor paths for Web preview")
    parser.add_argument("checkpoint", type=Path, help="Trusted training checkpoint (.pt)")
    parser.add_argument("beatmap", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-mode", choices=("sample", "argmax"), default="sample")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.checkpoint.parent / f"{args.beatmap.stem}.trajectory.json"
    if out.resolve() in (args.checkpoint.resolve(), args.beatmap.resolve()):
        parser.error("Output must differ from the checkpoint and beatmap")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    manifest = Path(__file__).resolve().parents[1] / "prepare/Cargo.toml"
    data = subprocess.check_output([
        "cargo", "run", "--release", "--manifest-path", manifest, "--",
        "features", "--osu-file", args.beatmap,
    ])
    segments = json.loads(data)["segments"]
    if not segments:
        parser.error("No eligible movement segments in this beatmap")
    paths = predict(checkpoint, segments, args.sample_mode, args.seed)
    payload = json.dumps({"segments": paths}, allow_nan=False, separators=(",", ":"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")
    print(f"{len(paths)} segments -> {out}")


if __name__ == "__main__":
    main()
