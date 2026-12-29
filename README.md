# osu-cursor-training

Offline pipeline for training a neural human-like cursor trajectory model from local osu!lazer data for Standard beatmap preview.

See [docs/USAGE.md](docs/USAGE.md) for the single-machine end-to-end `just` workflow, [docs/NEURAL_TRAINING.md](docs/NEURAL_TRAINING.md) for the full design and task checklist, and [docs/formats.md](docs/formats.md) for stage interface specifications.

## Web cursor preview

Use a trusted local checkpoint and a Standard NoMod difficulty. No replay or training dataset is required.

```sh
just preview-build  # once, with ../osu-beatmap-preview on feature/neural-preview
just preview-web runs/latest/best.pt "path/to/map.osu"
```

Open http://127.0.0.1:8787, load the same difficulty and import the trajectory JSON next to the checkpoint under playback settings > 画面 > 其他. See [quick preview](docs/USAGE.md#web-preview) for switching models and seeds.

## Structure

- `catalog/` — C# / .NET 8 CLI for read-only osu!lazer Realm querying and manifest export
- `prepare/` — Rust CLI for replay/beatmap parsing, Mod alignment, segmentation, filtering, and binary dataset generation
- `trainer/` — Python (`uv`) CPU PyTorch GRU + MDN training, evaluation, and FP32 weight export
- `docs/` — Design plan (`NEURAL_TRAINING.md`) and versioned file format specs (`formats.md`)
- `data/` — Local generated manifests and datasets (git-ignored)
- `runs/` — Local training checkpoints, metrics, and exported artifacts (git-ignored)
