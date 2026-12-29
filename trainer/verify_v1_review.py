"""Generate missing V1 review replays, then verify and pin their decoded frame streams."""
import argparse
import io
import lzma
import math
import struct
import subprocess
from pathlib import Path

from freeze_v2 import MODEL, read, sha
import json


def osr_string(stream):
    if stream.read(1) != b"\x0b":
        raise ValueError("Expected osu string")
    size = 0
    for shift in range(0, 35, 7):
        byte = stream.read(1)[0]
        size |= (byte & 127) << shift
        if byte < 128:
            return stream.read(size).decode()
    raise ValueError("Invalid length")


def verify(path, item):
    stream = io.BytesIO(path.read_bytes())
    if stream.read(5)[0] or osr_string(stream).lower() != item["md5"].lower():
        raise ValueError("Wrong ruleset or map")
    osr_string(stream)
    osr_string(stream)
    stream.read(19)
    if stream.read(4) != b"\x01\0\0\0" or stream.read(1) != b"\0":
        raise ValueError("Expected NF and empty life graph")
    stream.read(8)
    size = struct.unpack("<I", stream.read(4))[0]
    data = lzma.decompress(stream.read(size))
    time = 0
    first = None
    for event in data.rstrip(b",").split(b","):
        dt, x, y, keys = event.split(b"|")
        if int(dt) == -12345:
            continue
        if (int(keys) or not math.isfinite(float(x)) or not math.isfinite(float(y))
                or (first is not None and int(dt) <= 0)):
            raise ValueError("Invalid preview frame")
        time += int(dt)
        if first is None:
            first = time
    if first is None or first > item["start_map_ms"] or time < item["end_map_ms"]:
        raise ValueError(f"Review window outside preview: {path}")
    return sha(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/dataset_v2/frozen"))
    parser.add_argument("--prepare", type=Path, default=Path("prepare/target/release/prepare.exe"))
    args = parser.parse_args()
    run = args.out / "v1"
    if sha((run / "previews/model/model.bin").read_bytes()) != MODEL:
        raise ValueError("Wrong baseline")
    hashes = {}
    for item in read(args.out / "review.json"):
        if item["hr"] or item["rate"] != 1 or not item["map_key"].startswith("beatmap_id:"):
            raise ValueError("V1 preview requires unflipped, normal-speed online maps")
        bid = item["map_key"].split(":")[1]
        path = run / "previews" / (bid + ".osr")
        if not path.exists():
            subprocess.run([args.prepare, "preview", run, bid], check=True)
        hashes[bid] = verify(path, item)
    target = args.out / "review_frames.json"
    if target.exists():
        if read(target) != hashes:
            raise ValueError("Baseline frames have changed")
    else:
        with target.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(hashes, out, sort_keys=True, indent=2)
    print(len(hashes), "verified previews", sha(target.read_bytes()))


if __name__ == "__main__":
    main()
