"""Export the continuous cursor network in Rust tensor order, little-endian FP32."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import torch

from model import RAW_DIM, geometry, load_best, sampling_args, sampling_options


@torch.no_grad()
def export(run_dir, out, args=None):
    net, ck = load_best(run_dir)
    sampling = sampling_options(args, ck)
    names = (
        "slider_encoder.weight", "slider_encoder.bias",
        "conv_in.weight", "conv_in.bias",
        "conv_mid.weight", "conv_mid.bias",
        "conv_far.weight", "conv_far.bias",
        "gru.weight_ih_l0", "gru.weight_hh_l0",
        "gru.bias_ih_l0", "gru.bias_hh_l0",
        "gru.weight_ih_l0_reverse", "gru.weight_hh_l0_reverse",
        "gru.bias_ih_l0_reverse", "gru.bias_hh_l0_reverse",
        "head.weight", "head.bias",
        "landing.weight", "landing.bias",
    )
    state = net.state_dict()
    if set(names) != set(state) or not all(torch.isfinite(x).all() for x in state.values()):
        raise ValueError("unexpected or non-finite model parameters")
    payload = b"".join(state[k].numpy().astype("<f4").tobytes() for k in names)
    step = ck["train_meta"]["step_ms"]
    binary = struct.pack("<8sII", b"OSUCM006", step, zlib.crc32(payload)) + payload
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.bin").write_bytes(binary)

    def write(name, obj):
        (out / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")

    write("model_meta.json", dict(architecture=ck["architecture"], epoch=ck["epoch"], sampling=sampling,
          step_ms=step, sha256=hashlib.sha256(binary).hexdigest(),
          tensors={k: list(state[k].shape) for k in names}))
    write("feature_stats.json", dict(time_divisors=[64, 32, 1000], center=[256, 192],
          position_divisor=192, displacement_divisor="circle_radius", raw_dim=RAW_DIM))
    # Synthetic map-only inputs keep export independent of player data.
    x = torch.randn(1, 21, RAW_DIM, generator=torch.Generator().manual_seed(42))
    x[..., :3] = torch.tensor([step, 32, 900])
    x[..., 3:27:6] = 256 + 60 * x[..., 3:27:6]
    x[..., 4:27:6] = 192 + 60 * x[..., 4:27:6]
    x[..., 27] = 1
    features = geometry(x)
    ctx = net.encode_context(features)
    hidden, _ = net.gru(ctx)
    outputs = torch.cat((net.head(hidden), net.landing(hidden)), -1)
    write("reference_io.json", dict(inputs=x[0].tolist(), outputs=outputs[0].tolist()))
    print(f"Exported epoch {ck['epoch']} to {out / 'model.bin'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--dataset", type=Path, help="Accepted for the shared training workflow")
    sampling_args(parser)
    args = parser.parse_args()
    export(args.run_dir, args.out_dir or args.run_dir / "export", args)
