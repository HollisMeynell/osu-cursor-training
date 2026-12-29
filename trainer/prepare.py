"""Build both continuous trajectory partitions from a catalog in one prepare step."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile

from dataset_v2 import DatasetV2
from freeze_v2 import components, key, rank, sha


def partition(manifest, frozen, limit):
    raw = manifest.read_bytes()
    catalog = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    aliases = components(catalog)
    groups = defaultdict(list)
    for record in catalog[:limit]:
        name = key(record)
        group = aliases[name]
        groups[group].append(dict(group=group, map_key=name, score_id=record["score_id"],
                                  md5=record["beatmap_md5"].lower()))
    if len(groups) < 2:
        raise ValueError("Need at least two distinct maps for training and validation")

    # Keep all ID/content aliases together, independent of catalog order.
    ordered = sorted(groups, key=rank)
    target = sum(map(len, groups.values())) * 0.15
    parts = {"train": [], "validation": [], "holdout": []}
    for i, group in enumerate(ordered):
        validation = i < len(ordered) - 1 and len(parts["validation"]) < target
        parts["validation" if validation else "train"].extend(groups[group])
    frozen.mkdir()
    hashes = {}
    for split, records in parts.items():
        name = split + ".json"
        data = json.dumps(records).encode()
        (frozen / name).write_bytes(data)
        hashes[name] = sha(data)
    summary = dict(manifest_sha256=sha(raw), sha256=hashes)
    (frozen / "summary.json").write_text(json.dumps(summary), encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--files-dir", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--step", type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        frozen = stage / "frozen"
        partition(args.manifest, frozen, args.limit)
        command = ["cargo", "run", "--release", "--manifest-path", "prepare/Cargo.toml",
                   "--", "build-v2", "--full", "--manifest", str(args.manifest),
                   "--threads", str(args.threads), "--step", str(args.step),
                   "--frozen", str(frozen)]
        if args.files_dir:
            command.extend(["--files-dir", str(args.files_dir)])
        for name in ("fit", "dev"):
            folder = stage / name
            flags = ["--validation"] if name == "dev" else []
            subprocess.run([*command, "--out", str(folder), *flags], check=True)
            print(f"Verifying {name} and caching note mask...", flush=True)
            dataset = DatasetV2(folder, verify=True)
            dataset.save_mask()
            meta = dataset.meta
            del dataset  # Release the mapped steps file before publishing on Windows.
            if not meta["positions"]:
                raise ValueError(f"No usable positions in {name}")

        # Publish only completed data. Leave unrelated files and old runs alone.
        for name in ("fit", "dev", "frozen"):
            dest = args.out / name
            dest.mkdir(exist_ok=True)
            for file in sorted((stage / name).iterdir(), key=lambda f: f.name in
                               ("meta.json", "summary.json")):
                file.replace(dest / file.name)
    print(f"Prepared training and validation data in {args.out}")


if __name__ == "__main__":
    main()
