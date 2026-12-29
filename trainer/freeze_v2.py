"""Freeze V2 development inputs from a complete, ordered Rust inventory."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
SCENES = ("short", "compact", "jumps", "still", "stop", "bend", "even", "odd",
          "short_far", "pause", "sparse")
MODEL = "d5242a05abfeb96f7e8752f58db6342339146e164957cff3acadcd17ecee37a3"
V1 = Path("runs/exp1")
CATALOG = Path("data/catalog/manifest.jsonl")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rank(value):
    return sha(f"{SEED}:{value}".encode())


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(r):
    bid = r["beatmap_id"]
    return f"beatmap_id:{bid}" if bid and bid > 0 else "md5:" + r["beatmap_md5"].lower()


def components(catalog):
    # Join even through rejected records, so ID and content aliases cannot leak.
    parents = {}

    def root(x):
        parents.setdefault(x, x)
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for r in catalog:
        a, b = root(key(r)), root("md5:" + r["beatmap_md5"].lower())
        parents[max(a, b)] = min(a, b)
    return {k: root(k) for k in parents}


def split_groups(groups, aliases, old, viewed):
    def roots(keys):
        return {aliases[k] for k in keys}

    train = roots(old["train_map_keys"])
    val = roots(old["val_map_keys"])
    dev = roots(viewed)
    # V1 validation affected checkpoint selection. Reserve only wholly unseen maps.
    return {g: ("train" if g in train else "validation" if g in val
                else "train" if g in dev else "holdout") for g in groups}


def profile(items):
    maps = Counter(r["group"] for r in items)
    players = Counter(r["player"] for r in items)
    comparable = defaultdict(list)
    for r in items:
        comparable[r["md5"], r["rate"], r["hr"]].append(r)
    repeated = [rs for rs in comparable.values() if len(rs) > 1]
    return dict(maps=len(maps), replays=len(items), players=len(players),
                max_per_map=max(maps.values(), default=0),
                max_per_player=max(players.values(), default=0),
                repeat_maps=len({rs[0]["group"] for rs in repeated}),
                repeated_replays=sum(map(len, repeated)),
                extra_replays=sum(len(rs)-1 for rs in repeated),
                multi_player_maps=len({rs[0]["group"] for rs in repeated
                                       if len({r["player"] for r in rs}) > 1}))


def report(items):
    result = profile(items)
    result["hours"] = round(sum(r["duration_ms"] for r in items) / 3600000, 2)
    result["scenes"] = {}
    for name in SCENES:
        matches = [r for r in items if name in r["scenes"]]
        result["scenes"][name] = dict(profile(matches),
                                     windows=sum(r["scenes"][name][0] for r in matches))
    return result


def cap(group):
    seen = set()
    chosen = []
    ordered = sorted(group, key=lambda r: rank(r["score_id"]))
    for r in ordered:
        if r["player"] not in seen:
            chosen.append(r)
            seen.add(r["player"])
    chosen.extend(r for r in ordered if r not in chosen)
    return chosen[:3]


def review(items):
    selected = []
    used = set()
    for name in SCENES:
        matches = [r for r in items if name in r["scenes"]]
        for _ in range(2):
            if not matches:
                break
            r = min(matches, key=lambda r: (r["group"] in used, r["hr"] or r["rate"] != 1,
                                           rank(name + r["score_id"])))
            used.add(r["group"])
            matches = [x for x in matches if x["group"] != r["group"]]
            _, a, b = r["scenes"][name]
            selected.append(dict(scene=name, score_id=r["score_id"], map_key=r["map_key"],
                                 md5=r["md5"], mods=r["mods"], rate=r["rate"], hr=r["hr"],
                                 start_real_ms=a, end_real_ms=b,
                                 start_map_ms=a*r["rate"], end_map_ms=b*r["rate"]))
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/dataset_v2"))
    parser.add_argument("--out", type=Path, default=Path("data/dataset_v2/frozen"))
    args = parser.parse_args()
    source = sha(CATALOG.read_bytes())
    catalog = rows(CATALOG)
    aliases = components(catalog)
    index = {r["score_id"]: r for r in catalog}
    inventory = rows(args.data / "inventory.jsonl")
    coverage = read(args.data / "coverage.json")
    if (coverage["manifest_sha256"] != source or coverage["manifest_errors"]
            or sum(c["total"] for c in coverage["coverage"].values()) != len(catalog)
            or sum(c["aligned"] for c in coverage["coverage"].values()) != len(inventory)):
        raise ValueError("Incomplete inventory or mismatched source")
    groups = defaultdict(list)
    seen = set()
    order = {sid: i for i, sid in enumerate(index)}
    previous = -1
    for r in inventory:
        sid = r["score_id"]
        m = index[sid]
        if (order[sid] <= previous or r["source"] != source or key(m) != r["map_key"]
                or r["md5"].lower() != m["beatmap_md5"].lower() or not r["md5"]):
            raise ValueError("Invalid inventory order or provenance")
        previous = order[sid]
        if m["replay_hash"] in seen:
            raise ValueError("Duplicate replay content")
        seen.add(m["replay_hash"])
        r["group"] = aliases[key(m)]
        r["player"] = m["player"]
        groups[r["group"]].append(r)

    old = read(V1 / "split.json")
    viewed = {r["map_key"] for r in inventory[:512]}
    viewed.update("beatmap_id:" + p.stem for p in (V1 / "previews").glob("*.osr"))
    viewed.add("beatmap_id:2618287")
    splits = split_groups(groups, aliases, old, viewed)
    output = {}
    # Check both identifiers independently of the grouping implementation.
    for field in ("map_key", "md5"):
        owners = {}
        for r in inventory:
            part = splits[r["group"]]
            if owners.setdefault(r[field], part) != part:
                raise ValueError(f"{field} leakage")
    summary = dict(seed=SEED, manifest_sha256=source,
                   inventory_sha256=sha((args.data / "inventory.jsonl").read_bytes()),
                   viewed_groups=sorted({aliases[k] for k in viewed}), all=report(inventory))
    for part in ("train", "validation", "holdout"):
        subset = [r for r in inventory if splits[r["group"]] == part]
        summary[part] = report(subset)
        output[part + ".json"] = [{k:r[k] for k in ("group","map_key","md5","score_id")}
                                  for r in subset]
        if part == "holdout":
            continue
        budget = [r for g in sorted(groups, key=rank) if splits[g] == part for r in cap(groups[g])]
        summary[part + "_budget"] = report(budget)
        output[part + "_budget.json"] = [r["score_id"] for r in budget]
        if part == "train":
            output["review.json"] = review(budget)
        pilot = list(dict.fromkeys(x["score_id"] for x in output["review.json"])) if part == "train" else []
        included = set(pilot)
        pilot.extend(r["score_id"] for r in budget if r["score_id"] not in included)
        output[part + "_pilot.json"] = pilot[:128 if part == "train" else 32]

    model = V1 / "previews/model"
    meta = read(model / "model_meta.json")
    if meta["checkpoint_epoch"] != 3 or sha((model / "model.bin").read_bytes()) != MODEL:
        raise ValueError("exp1 preview changed, expected the epoch 3 snapshot")
    summary["baseline"] = dict(epoch=3, seed=42, model_sha256=MODEL, commit="24380d6",
                               metrics=next(r for r in rows(V1 / "metrics.jsonl") if r["epoch"] == 3))
    frozen = {name: (json.dumps(data, sort_keys=True, indent=2)+"\n").encode()
              for name, data in output.items()}
    for path in [V1 / "split.json", V1 / "config.json", V1 / "previews/2618287.osr",
                 model / "model.bin", model / "model_meta.json", model / "feature_stats.json",
                 model / "reference_io.json"]:
        frozen["v1/" + path.relative_to(V1).as_posix()] = path.read_bytes()
    summary["sha256"] = {name:sha(data) for name,data in frozen.items()}
    frozen["summary.json"] = (json.dumps(summary, sort_keys=True, indent=2)+"\n").encode()
    for name, data in frozen.items():
        path = args.out / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Refusing to replace frozen data: {path}")
    for name, data in frozen.items():
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
    print("summary.json", sha(frozen["summary.json"]))


if __name__ == "__main__":
    main()
