"""Memory-mapped V2 pilot data and offline integrity checks."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


class DatasetV2:
    def __init__(self, root, frozen=None, *, verify=True):
        self.root = root = Path(root)
        frozen = Path(frozen) if frozen else root.parent / "frozen"
        meta = self.meta = json.loads((root / "meta.json").read_bytes())
        require(meta["schema"] == "cursor-v2.4" and meta["stride"] == 292,
                "Non-uniform jump reference / context features missing. Run just prepare.")
        n = meta["rows"]
        require(n > 0 and (root / "steps.bin").stat().st_size == n * 292, "invalid file size")
        self.rows = np.memmap(root / "steps.bin", dtype="<f4", mode="r", shape=(n, 73))
        self.sequences = list(lines(root / "sequences.jsonl"))
        if verify:
            self._verify(frozen)
        elif self.mask_path.is_file():
            self.note_mask = np.load(self.mask_path, mmap_mode="r", allow_pickle=False)
            require(self.note_mask.shape == (n,) and self.note_mask.dtype == np.bool_,
                    "invalid note mask")
        else:
            print(f"{root}: building note mask from events (one-time cache)", flush=True)
            self._mark_notes(self.events())
            self.save_mask()

    @property
    def mask_path(self):
        # Use the recorded hashes without rereading the payloads.
        key = hashlib.sha256(json.dumps(self.meta["sha256"], sort_keys=True).encode()).hexdigest()
        return self.root / f"notes-v1-{key}.npy"

    def save_mask(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            tmp = Path(folder) / "notes.npy"
            np.save(tmp, self.note_mask, allow_pickle=False)
            tmp.replace(self.mask_path)

    def _verify(self, frozen):
        root, meta, n = self.root, self.meta, len(self.rows)
        for name in ("steps.bin", "events.jsonl", "sequences.jsonl", "rejected.jsonl"):
            require(digest(root / name) == meta["sha256"][name], f"hash mismatch {name}")
        summary = json.loads((frozen / "summary.json").read_bytes())
        require(meta["manifest"] == summary["manifest_sha256"] and
                meta["frozen"] == summary["sha256"], "wrong frozen source")

        def read(name):
            require(digest(frozen / name) == meta["frozen"][name], f"split hash mismatch {name}")
            return json.loads((frozen / name).read_bytes())

        owners, scores = {}, {}
        split = meta["split"]
        require(split in ("train", "validation"), "unknown split")
        for part in ("train", "validation", "holdout"):
            for item in read(part + ".json"):
                for field in ("map_key", "md5", "group"):
                    require(owners.setdefault((field, item[field]), part) == part, "split leakage")
                sid = item["score_id"]
                require(sid not in scores, "duplicate score")
                scores[sid] = part, item
        ids = ([sid for sid, (part, _) in scores.items() if part == split]
               if meta.get("full") else read(split + "_pilot.json")[:meta["scores"]])
        allowed = set(ids)
        require(len(allowed) == meta["scores"] and all(scores[s][0] == split for s in ids),
                "invalid partition size or membership")
        cursor = positions = velocities = 0
        for seq in self.sequences:
            a, b = seq["first"], seq["stop"]
            sid = seq["score_id"]
            require(sid in allowed and all(seq[k] == scores[sid][1][k] for k in ("map_key", "md5")),
                    "foreign sequence")
            require(cursor == a < b <= n and 0 <= seq["object_first"] <= seq["object_stop"],
                    "invalid range")
            x = self.rows[a:b]
            require(np.isfinite(x).all() and (x[:, :2] > 0).all() and
                    (x[:, 0] <= meta["step_ms"]).all() and
                    abs(x[:, 0].sum(dtype=np.float64) - (seq["end"] - seq["start"])) < 0.01,
                    "invalid timing or value")
            require((x[0, 3:5] == 0).all() and np.isin(x[1:, 3], [0.5, 1]).all() and
                    np.array_equal(x[1:, 4], (x[1:, 3] == 1) & (x[:-1, 3] == 1)), "invalid mask")
            positions += np.count_nonzero(x[:, 3])
            velocities += np.count_nonzero(x[:, 4])
            cursor = b
        require((cursor, positions, velocities) == (n, meta["positions"], meta["velocities"]),
                "step totals differ")
        self._mark_notes(self._checked_events(allowed))
        for record in lines(root / "rejected.jsonl"):
            require(record["score_id"] in allowed, "foreign rejection")

    def _checked_events(self, allowed):
        meta = self.meta
        seen, completed = set(), set()
        current = None
        total = 0
        arrivals = presses = 0
        for event in self.events():
            sid, key = event["score_id"], event["object"]
            if sid != current:
                require(sid in allowed and sid not in completed, "foreign or repeated score")
                completed.add(sid)
                current = sid
                seen.clear()
            require(key not in seen, "duplicate event")
            seen.add(key)
            total += 1
            require(event["valid"] == (event["arrival"] is not None), "invalid arrival mask")
            arrivals += event["valid"]
            presses += event["press"] is not None
            yield event
        require((total, arrivals, presses) == (meta["events"], meta["arrivals"], meta["presses"]),
                "event totals differ")

    def _mark_notes(self, events):
        # Rust writes each score contiguously. Bound memory to one score's objects.
        current = None
        self.note_mask = np.zeros(len(self.rows), dtype=bool)
        ranges = {}
        for seq in self.sequences:
            ranges.setdefault(seq["score_id"], []).append(seq)
        heads = []

        def mark_heads(score):
            # Circle and slider starts are step endpoints. Use replay position
            # at note time, including stops with ambiguous closest approach.
            for seq in ranges.get(score, ()):
                a, b = seq["first"], seq["stop"]
                ends = seq["start"] + self.rows[a:b, 0].cumsum(dtype=np.float64)
                times = np.asarray(heads)
                idx = ends.searchsorted(times - .01).clip(max=len(ends)-1)
                self.note_mask[a + idx[np.abs(ends[idx] - times) <= .01]] = True
            heads.clear()

        for event in events:
            if event["score_id"] != current:
                mark_heads(current)
                current = event["score_id"]
            if event["kind"] in ("Circle", "Slider") and event.get("at") is not None:
                heads.append(event["time"])
        mark_heads(current)

    def events(self):
        return lines(self.root / "events.jsonl")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        seq = self.sequences[index]
        x = self.rows[seq["first"]:seq["stop"]]
        return dict(features=np.concatenate((x[:, :3], x[:, 5:29], x[:, 37:]), axis=1),
                    note_mask=self.note_mask[seq["first"]:seq["stop"]],
                    target=x[:, 29:37].reshape(-1, 4, 2), position_weight=x[:, 3],
                    velocity_mask=x[:, 4].astype(bool), sequence=seq)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--frozen")
    parser.add_argument("--compare")
    parser.add_argument("--examples", type=int, default=1)
    args = parser.parse_args()
    ds = DatasetV2(args.root, args.frozen)
    if args.compare:
        require(ds.meta == DatasetV2(args.compare, args.frozen).meta, "build outputs differ")
        print("Identical metadata and payload hashes")
    m = ds.meta
    print({k: m[k] for k in ("rows", "positions", "velocities", "events", "arrivals", "presses")})
    examples = {}
    for e in ds.events():
        groups = ["arrival" if e["valid"] else "ambiguous"]
        if e["motion"]:
            groups.append(e["motion"]["class"])
        s = e["slider"]
        if s and s["compact"]:
            groups.append("still" if s["still"] else "moving")
        if s and s["spans"] == 1 and s["duration"] <= 180 and s["early"] is not None:
            groups.append("early" if s["early"] else "other_short")
        for key in groups:
            examples[key] = examples.get(key, 0) + 1
            if examples[key] <= args.examples:
                print(key, json.dumps(e))
    print(examples)
    if m["events"]:
        print("arrival masked", 1 - m["arrivals"] / m["events"],
              "press masked", 1 - m["presses"] / m["events"])
    report = ds.root / "benchmark.json"
    if report.exists():
        for item in json.loads(report.read_bytes()):
            r = item.pop("report")
            peaks = r["overshoot_peaks"]["frames"]
            print(item, "bytes", r["label_bytes"], "peak retention",
                  r["peaks_retained"] / peaks if peaks else None,
                  {k: r[k]["mean_px"] for k in ("held_out", "short_repeats", "stops", "overshoot_peaks")})


if __name__ == "__main__":
    main()
