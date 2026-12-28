"""Beatmap-grouped dataset loading, feature standardization, and sequence masking (stage C1)."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

DATASET_FORMAT_VERSION = "v1"
FEATURE_VERSION = "v1"
INPUT_DIM = 32
TARGET_DIM = 28
ROW_FLOATS = INPUT_DIM + TARGET_DIM  # 60
BYTES_PER_SAMPLE = ROW_FLOATS * 4  # 240
BYTES_PER_WEIGHT = 4

NUM_CONTEXT_SEGMENTS = 5
SEGMENT_STRIDE = 5
CONTEXT_VALID_INDICES: tuple[int, ...] = (4, 9, 14, 19, 24)
BINARY_FEATURE_INDICES: tuple[int, ...] = (4, 9, 14, 19, 24, 29, 30)
GLOBAL_CONTINUOUS_INDICES: tuple[int, ...] = (25, 26, 27, 28, 31)

EXPECTED_INPUT_FIELDS: tuple[tuple[str, str], ...] = (
    ("seg_m2_dx", "continuous"),
    ("seg_m2_dy", "continuous"),
    ("seg_m2_dt_ms", "continuous"),
    ("seg_m2_len", "continuous"),
    ("seg_m2_valid", "binary"),
    ("seg_m1_dx", "continuous"),
    ("seg_m1_dy", "continuous"),
    ("seg_m1_dt_ms", "continuous"),
    ("seg_m1_len", "continuous"),
    ("seg_m1_valid", "binary"),
    ("seg_cur_dx", "continuous"),
    ("seg_cur_dy", "continuous"),
    ("seg_cur_dt_ms", "continuous"),
    ("seg_cur_len", "continuous"),
    ("seg_cur_valid", "binary"),
    ("seg_p1_dx", "continuous"),
    ("seg_p1_dy", "continuous"),
    ("seg_p1_dt_ms", "continuous"),
    ("seg_p1_len", "continuous"),
    ("seg_p1_valid", "binary"),
    ("seg_p2_dx", "continuous"),
    ("seg_p2_dy", "continuous"),
    ("seg_p2_dt_ms", "continuous"),
    ("seg_p2_len", "continuous"),
    ("seg_p2_valid", "binary"),
    ("circle_radius", "continuous"),
    ("preempt", "continuous"),
    ("direction_x", "continuous"),
    ("direction_y", "continuous"),
    ("start_is_slider", "binary"),
    ("end_is_slider", "binary"),
    ("speed", "continuous"),
)


class DatasetValidationError(ValueError):
    """Raised when a prepared dataset violates the v1 format contract."""


@dataclass(frozen=True, slots=True)
class SequenceSpan:
    """One contiguous valid movement sequence from `sequences.jsonl`."""

    score_id: str
    map_key: str
    start_row: int
    length: int
    first_object_index: int

    @property
    def end_row(self) -> int:
        return self.start_row + self.length


@dataclass(frozen=True, slots=True)
class BeatmapSplit:
    """Beatmap-grouped train/validation split guaranteeing zero `map_key` overlap."""

    train_sequences: list[SequenceSpan]
    val_sequences: list[SequenceSpan]
    train_map_keys: list[str]
    val_map_keys: list[str]
    val_ratio_requested: float
    seed: int

    @property
    def train_rows(self) -> int:
        return sum(seq.length for seq in self.train_sequences)

    @property
    def val_rows(self) -> int:
        return sum(seq.length for seq in self.val_sequences)

    def verify_disjoint(self) -> None:
        overlap = set(self.train_map_keys).intersection(self.val_map_keys)
        if overlap:
            sample_overlap = sorted(overlap)[:5]
            raise DatasetValidationError(
                f"Beatmap leakage detected between train and val splits: {sample_overlap}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.verify_disjoint()
        return {
            "schema_version": "v1",
            "seed": self.seed,
            "val_ratio_requested": self.val_ratio_requested,
            "train_map_count": len(self.train_map_keys),
            "val_map_count": len(self.val_map_keys),
            "train_sequence_count": len(self.train_sequences),
            "val_sequence_count": len(self.val_sequences),
            "train_row_count": self.train_rows,
            "val_row_count": self.val_rows,
            "train_map_keys": sorted(self.train_map_keys),
            "val_map_keys": sorted(self.val_map_keys),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path, sequences: Sequence[SequenceSpan]) -> BeatmapSplit:
        payload = json.loads(path.read_text(encoding="utf-8"))
        train_keys = list(payload["train_map_keys"])
        val_keys = list(payload["val_map_keys"])
        train_key_set = set(train_keys)
        val_key_set = set(val_keys)
        if train_key_set.intersection(val_key_set):
            raise DatasetValidationError("Loaded split.json has overlapping train/val map_keys.")

        train_seqs: list[SequenceSpan] = []
        val_seqs: list[SequenceSpan] = []
        unknown_keys: set[str] = set()
        for seq in sequences:
            if seq.map_key in train_key_set:
                train_seqs.append(seq)
            elif seq.map_key in val_key_set:
                val_seqs.append(seq)
            else:
                unknown_keys.add(seq.map_key)

        if unknown_keys:
            raise DatasetValidationError(
                f"Dataset contains {len(unknown_keys)} map_key(s) absent from {path.name}."
            )

        split = cls(
            train_sequences=train_seqs,
            val_sequences=val_seqs,
            train_map_keys=sorted(train_key_set),
            val_map_keys=sorted(val_key_set),
            val_ratio_requested=float(payload.get("val_ratio_requested", 0.0)),
            seed=int(payload.get("seed", 0)),
        )
        split.verify_disjoint()
        return split


class PreparedDataset:
    """Memory-mapped reader for Rust `prepare` v1 dataset artifacts."""

    def __init__(self, dataset_dir: str | Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.meta_path = self.dataset_dir / "meta.json"
        if not self.meta_path.is_file():
            raise DatasetValidationError(f"Missing dataset metadata file: {self.meta_path}")

        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._validate_meta()

        layout = self.meta["layout"]
        self.sample_count = int(self.meta["sample_count"])
        if self.sample_count <= 0:
            raise DatasetValidationError(
                f"Dataset has sample_count={self.sample_count}; at least 1 valid sample is required."
            )

        self.samples_path = self.dataset_dir / str(layout.get("samples_file", "samples.bin"))
        self.weights_path = self.dataset_dir / str(layout.get("weights_file", "weights.bin"))
        self.sequences_path = self.dataset_dir / str(layout.get("sequences_file", "sequences.jsonl"))

        self._validate_binary_sizes()
        self.sequences: list[SequenceSpan] = self._load_and_validate_sequences()

        self._samples_mm = np.memmap(
            self.samples_path,
            dtype="<f4",
            mode="r",
            shape=(self.sample_count, ROW_FLOATS),
        )
        self._weights_mm = np.memmap(
            self.weights_path,
            dtype="<f4",
            mode="r",
            shape=(self.sample_count,),
        )

    def _validate_meta(self) -> None:
        fmt_ver = self.meta.get("dataset_format_version")
        if fmt_ver != DATASET_FORMAT_VERSION:
            raise DatasetValidationError(
                f"Unsupported dataset_format_version={fmt_ver!r}; expected {DATASET_FORMAT_VERSION!r}."
            )

        feat_ver = self.meta.get("feature_version")
        if feat_ver != FEATURE_VERSION:
            raise DatasetValidationError(
                f"Unsupported feature_version={feat_ver!r}; expected {FEATURE_VERSION!r}."
            )

        layout = self.meta.get("layout")
        if not isinstance(layout, dict):
            raise DatasetValidationError("meta.json missing 'layout' object.")

        expected_layout = {
            "dtype": "f32",
            "endianness": "little",
            "input_dim": INPUT_DIM,
            "target_dim": TARGET_DIM,
            "row_floats": ROW_FLOATS,
            "bytes_per_sample": BYTES_PER_SAMPLE,
            "bytes_per_weight": BYTES_PER_WEIGHT,
        }
        for key, expected in expected_layout.items():
            actual = layout.get(key)
            if actual != expected:
                raise DatasetValidationError(
                    f"Incompatible layout.{key}={actual!r}; expected {expected!r}."
                )

        input_fields = self.meta.get("input_fields")
        if not isinstance(input_fields, list) or len(input_fields) != INPUT_DIM:
            raise DatasetValidationError(
                f"meta.json input_fields must have length {INPUT_DIM}."
            )
        for idx, (expected_name, expected_kind) in enumerate(EXPECTED_INPUT_FIELDS):
            spec = input_fields[idx]
            if (
                spec.get("index") != idx
                or spec.get("name") != expected_name
                or spec.get("kind") != expected_kind
            ):
                raise DatasetValidationError(
                    f"Feature field mismatch at index {idx}: got {spec!r}, "
                    f"expected name={expected_name!r}, kind={expected_kind!r}."
                )

    def _validate_binary_sizes(self) -> None:
        if not self.samples_path.is_file():
            raise DatasetValidationError(f"Missing samples file: {self.samples_path}")
        if not self.weights_path.is_file():
            raise DatasetValidationError(f"Missing weights file: {self.weights_path}")
        if not self.sequences_path.is_file():
            raise DatasetValidationError(f"Missing sequences file: {self.sequences_path}")

        expected_samples_bytes = self.sample_count * BYTES_PER_SAMPLE
        actual_samples_bytes = self.samples_path.stat().st_size
        if actual_samples_bytes != expected_samples_bytes:
            raise DatasetValidationError(
                f"{self.samples_path.name} byte size mismatch: actual={actual_samples_bytes}, "
                f"expected={expected_samples_bytes} (240 * {self.sample_count})."
            )

        expected_weights_bytes = self.sample_count * BYTES_PER_WEIGHT
        actual_weights_bytes = self.weights_path.stat().st_size
        if actual_weights_bytes != expected_weights_bytes:
            raise DatasetValidationError(
                f"{self.weights_path.name} byte size mismatch: actual={actual_weights_bytes}, "
                f"expected={expected_weights_bytes} (4 * {self.sample_count})."
            )

    def _load_and_validate_sequences(self) -> list[SequenceSpan]:
        sequences: list[SequenceSpan] = []
        with self.sequences_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(
                        f"Invalid JSON in {self.sequences_path.name} line {line_no}: {exc}"
                    ) from exc

                try:
                    span = SequenceSpan(
                        score_id=str(rec["score_id"]),
                        map_key=str(rec["map_key"]),
                        start_row=int(rec["start_row"]),
                        length=int(rec["length"]),
                        first_object_index=int(rec["first_object_index"]),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise DatasetValidationError(
                        f"Malformed sequence record at line {line_no}: {exc}"
                    ) from exc

                if not span.map_key:
                    raise DatasetValidationError(
                        f"Empty map_key in {self.sequences_path.name} line {line_no}."
                    )
                if span.start_row < 0 or span.length <= 0 or span.end_row > self.sample_count:
                    raise DatasetValidationError(
                        f"Out-of-bounds sequence span at line {line_no}: "
                        f"[{span.start_row}, {span.end_row}) vs sample_count={self.sample_count}."
                    )
                sequences.append(span)

        if not sequences:
            raise DatasetValidationError("sequences.jsonl contains no sequence records.")

        ordered = sorted(sequences, key=lambda s: s.start_row)
        cursor = 0
        for seq in ordered:
            if seq.start_row < cursor:
                raise DatasetValidationError(
                    f"Overlapping sequence span at start_row={seq.start_row} (previous ended at {cursor})."
                )
            if seq.start_row > cursor:
                raise DatasetValidationError(
                    f"Uncovered rows [{cursor}, {seq.start_row}) in sequences.jsonl."
                )
            cursor = seq.end_row

        if cursor != self.sample_count:
            raise DatasetValidationError(
                f"sequences.jsonl covers {cursor} rows, expected {self.sample_count}."
            )

        meta_seq_count = self.meta.get("sequence_count")
        if meta_seq_count is not None and int(meta_seq_count) != len(ordered):
            raise DatasetValidationError(
                f"meta.json sequence_count={meta_seq_count} != sequences.jsonl count={len(ordered)}."
            )

        return ordered

    def read_slice(
        self, start_row: int, length: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read a contiguous row slice as float32 `(features [L, 32], targets [L, 28], weights [L])`."""
        end_row = start_row + length
        block = np.array(self._samples_mm[start_row:end_row], dtype=np.float32, copy=True)
        features = np.ascontiguousarray(block[:, :INPUT_DIM])
        targets = np.ascontiguousarray(block[:, INPUT_DIM:])
        weights = np.array(self._weights_mm[start_row:end_row], dtype=np.float32, copy=True)
        return features, targets, weights

    def read_features(self, start_row: int, end_row: int) -> np.ndarray:
        return self._samples_mm[start_row:end_row, :INPUT_DIM]

    def read_rows(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        samples = self._samples_mm[rows]
        return samples[..., :INPUT_DIM], samples[..., INPUT_DIM:], self._weights_mm[rows]


def split_by_map_key(
    sequences: Sequence[SequenceSpan],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> BeatmapSplit:
    """Split contiguous sequences into train/val strictly grouped by `map_key`."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    rows_by_map: dict[str, int] = {}
    seqs_by_map: dict[str, list[SequenceSpan]] = {}
    for seq in sequences:
        rows_by_map[seq.map_key] = rows_by_map.get(seq.map_key, 0) + seq.length
        seqs_by_map.setdefault(seq.map_key, []).append(seq)

    map_keys = sorted(rows_by_map.keys())
    if len(map_keys) < 2:
        raise DatasetValidationError(
            f"Beatmap-grouped split requires at least 2 distinct map_keys, found {len(map_keys)}."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(map_keys))
    shuffled_keys = [map_keys[int(i)] for i in perm]

    total_rows = sum(rows_by_map.values())
    target_val_rows = max(1, int(round(total_rows * val_ratio)))

    # Pick prefix length k in [1, len(map_keys) - 1] whose cumulative rows best matches target_val_rows.
    best_k = 1
    best_diff = math.inf
    running = 0
    for k in range(1, len(shuffled_keys)):
        running += rows_by_map[shuffled_keys[k - 1]]
        diff = abs(running - target_val_rows)
        if diff < best_diff:
            best_diff = diff
            best_k = k

    val_key_set = set(shuffled_keys[:best_k])
    train_key_set = set(shuffled_keys[best_k:])

    train_sequences: list[SequenceSpan] = []
    val_sequences: list[SequenceSpan] = []
    for seq in sequences:
        if seq.map_key in val_key_set:
            val_sequences.append(seq)
        else:
            train_sequences.append(seq)

    split = BeatmapSplit(
        train_sequences=train_sequences,
        val_sequences=val_sequences,
        train_map_keys=sorted(train_key_set),
        val_map_keys=sorted(val_key_set),
        val_ratio_requested=val_ratio,
        seed=seed,
    )
    split.verify_disjoint()
    return split


class _BatchVarianceAccumulator:
    """Numerically stable Chan's parallel batch variance accumulator in float64."""

    def __init__(self, width: int) -> None:
        self.count = np.zeros(width, dtype=np.int64)
        self.mean = np.zeros(width, dtype=np.float64)
        self.m2 = np.zeros(width, dtype=np.float64)

    def update(self, values: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        """Update columns with `values` of shape `[N, width]` and optional bool mask `[N, width]`."""
        if values.size == 0:
            return
        vals = np.asarray(values, dtype=np.float64)
        if valid_mask is None:
            mask = np.isfinite(vals)
        else:
            mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(vals)

        for col in range(vals.shape[1]):
            col_vals = vals[mask[:, col], col]
            n_b = int(col_vals.size)
            if n_b == 0:
                continue
            mean_b = float(col_vals.mean())
            m2_b = float(np.sum((col_vals - mean_b) ** 2))

            n_a = int(self.count[col])
            if n_a == 0:
                self.count[col] = n_b
                self.mean[col] = mean_b
                self.m2[col] = m2_b
            else:
                n_total = n_a + n_b
                delta = mean_b - self.mean[col]
                self.mean[col] += delta * (n_b / n_total)
                self.m2[col] += m2_b + (delta * delta) * (n_a * n_b / n_total)
                self.count[col] = n_total

    def finalize(self, std_floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean_out = np.zeros_like(self.mean, dtype=np.float32)
        std_out = np.ones_like(self.mean, dtype=np.float32)
        for col in range(self.mean.shape[0]):
            n = int(self.count[col])
            if n <= 0:
                continue
            mean_out[col] = np.float32(self.mean[col])
            var = max(float(self.m2[col]) / n, 0.0)
            std = math.sqrt(var)
            # Constant features (such as seg_cur_dy == 0) keep std = 1.0 to avoid amplifying rounding noise.
            std_out[col] = np.float32(std if std >= std_floor else 1.0)
        return mean_out, std_out, self.count.copy()

    def merge(self, other: _BatchVarianceAccumulator) -> None:
        total = self.count + other.count
        delta = other.mean - self.mean
        fraction = other.count / np.maximum(total, 1)
        self.mean += delta * fraction
        self.m2 += other.m2 + delta**2 * self.count * fraction
        self.count = total


@dataclass(frozen=True)
class FeatureStandardizer:
    """Feature standardization statistics computed strictly from valid training rows.

    Rules matching `docs/NEURAL_TRAINING.md` section 2:
    - Binary columns (`4, 9, 14, 19, 24, 29, 30`) are never standardized (`mean=0, std=1`).
    - Context segment continuous columns (`5*s + 0..3`) are fitted only where `valid > 0.5`.
    - During transform, any context segment with `valid <= 0.5` is zeroed across all 5 entries.
    """

    mean: np.ndarray  # float32 [32]
    std: np.ndarray  # float32 [32]
    continuous_mask: np.ndarray  # bool [32]
    valid_counts: np.ndarray  # int64 [32]
    feature_version: str = FEATURE_VERSION
    std_floor: float = 1e-6

    @classmethod
    def fit(
        cls,
        dataset: PreparedDataset,
        train_sequences: Sequence[SequenceSpan],
        std_floor: float = 1e-6,
        chunk_rows: int = 16384,
        workers: int = 1,
        progress: Callable[[int, int], None] | None = None,
    ) -> FeatureStandardizer:
        if not train_sequences:
            raise DatasetValidationError("Cannot fit FeatureStandardizer on empty train_sequences.")

        continuous_mask = np.array(
            [kind == "continuous" for _, kind in EXPECTED_INPUT_FIELDS],
            dtype=bool,
        )
        acc = _BatchVarianceAccumulator(INPUT_DIM)

        if chunk_rows <= 0 or workers <= 0:
            raise ValueError("chunk_rows and workers must be positive.")
        # Each block can contain both splits. Only training rows contribute to the fit.
        train_rows = np.zeros(dataset.sample_count, dtype=bool)
        for seq in train_sequences:
            train_rows[seq.start_row:seq.end_row] = True

        def fit_block(start: int) -> _BatchVarianceAccumulator:
            end = min(start + chunk_rows, dataset.sample_count)
            selected = train_rows[start:end]
            block = _BatchVarianceAccumulator(INPUT_DIM)
            if selected.any():
                features = dataset.read_features(start, end)
                if not selected.all():
                    features = features[selected]
                mask = np.broadcast_to(continuous_mask, features.shape).copy()
                for valid_col in CONTEXT_VALID_INDICES:
                    mask[:, valid_col - 4:valid_col] = features[:, valid_col, None] > 0.5
                block.update(features, mask)
            return block

        starts = range(0, dataset.sample_count, chunk_rows)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            blocks = pool.map(fit_block, starts, buffersize=workers)
            for completed, block in enumerate(blocks, 1):
                acc.merge(block)
                if progress is not None:
                    progress(completed, len(starts))

        mean, std, valid_counts = acc.finalize(std_floor=std_floor)
        mean[~continuous_mask] = 0.0
        std[~continuous_mask] = 1.0
        valid_counts[~continuous_mask] = 0

        return cls(
            mean=mean,
            std=std,
            continuous_mask=continuous_mask,
            valid_counts=valid_counts,
            feature_version=FEATURE_VERSION,
            std_floor=std_floor,
        )

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Standardize raw features of shape `[..., 32]` into float32, keeping invalid segments all-zero."""
        raw = np.asarray(features, dtype=np.float32)
        if raw.shape[-1] != INPUT_DIM:
            raise ValueError(f"Expected last dimension {INPUT_DIM}, got {raw.shape[-1]}.")

        out = raw.copy()
        cont = self.continuous_mask
        out[..., cont] = (out[..., cont] - self.mean[cont]) / self.std[cont]

        for seg_idx in range(NUM_CONTEXT_SEGMENTS):
            base = seg_idx * SEGMENT_STRIDE
            invalid = raw[..., base + 4] <= 0.5
            if np.any(invalid):
                out[..., base : base + SEGMENT_STRIDE] = np.where(
                    invalid[..., None],
                    np.float32(0.0),
                    out[..., base : base + SEGMENT_STRIDE],
                )

        return out

    def to_dict(self) -> dict[str, Any]:
        fields = []
        for idx, (name, kind) in enumerate(EXPECTED_INPUT_FIELDS):
            fields.append(
                {
                    "index": idx,
                    "name": name,
                    "kind": kind,
                    "mean": float(self.mean[idx]),
                    "std": float(self.std[idx]),
                    "valid_train_count": int(self.valid_counts[idx]),
                }
            )
        return {
            "schema_version": "v1",
            "feature_version": self.feature_version,
            "input_dim": INPUT_DIM,
            "std_floor": float(self.std_floor),
            "context_segment_zeroing": {
                "num_segments": NUM_CONTEXT_SEGMENTS,
                "stride": SEGMENT_STRIDE,
                "valid_flag_offset": 4,
                "rule": "For each segment s in 0..4, if raw[5*s + 4] <= 0.5 then output[5*s .. 5*s + 4] = 0.0.",
            },
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "continuous_mask": [bool(v) for v in self.continuous_mask],
            "valid_counts": [int(v) for v in self.valid_counts],
            "fields": fields,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureStandardizer:
        feat_ver = str(payload.get("feature_version", ""))
        if feat_ver != FEATURE_VERSION:
            raise DatasetValidationError(
                f"Incompatible standardizer feature_version={feat_ver!r}; expected {FEATURE_VERSION!r}."
            )
        mean = np.asarray(payload["mean"], dtype=np.float32)
        std = np.asarray(payload["std"], dtype=np.float32)
        continuous_mask = np.asarray(payload["continuous_mask"], dtype=bool)
        valid_counts = np.asarray(
            payload.get("valid_counts", [0] * INPUT_DIM), dtype=np.int64
        )
        if mean.shape != (INPUT_DIM,) or std.shape != (INPUT_DIM,) or continuous_mask.shape != (INPUT_DIM,):
            raise DatasetValidationError("Standardizer arrays must have shape (32,).")
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0.0):
            raise DatasetValidationError("Standardizer mean/std must be finite with strictly positive std.")
        return cls(
            mean=mean,
            std=std,
            continuous_mask=continuous_mask,
            valid_counts=valid_counts,
            feature_version=feat_ver,
            std_floor=float(payload.get("std_floor", 1e-6)),
        )

    @classmethod
    def load_json(cls, path: Path) -> FeatureStandardizer:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class SequenceChunkDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Slices contiguous sequences into non-overlapping chunks of length `<= seq_len`.

    Sequence internal order is strictly preserved; DataLoader shuffling only reorders chunks.
    """

    def __init__(
        self,
        dataset: PreparedDataset,
        sequences: Sequence[SequenceSpan],
        standardizer: FeatureStandardizer,
        seq_len: int = 32,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}.")
        self.dataset = dataset
        self.standardizer = standardizer
        self.seq_len = seq_len
        self.chunks: list[tuple[int, int]] = []
        for seq in sequences:
            for offset in range(0, seq.length, seq_len):
                length = min(seq_len, seq.length - offset)
                self.chunks.append((seq.start_row + offset, length))

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def total_segments(self) -> int:
        return sum(length for _, length in self.chunks)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start_row, length = self.chunks[index]
        raw_features, targets, weights = self.dataset.read_slice(start_row, length)
        std_features = self.standardizer.transform(raw_features)
        return (
            torch.from_numpy(std_features),
            torch.from_numpy(targets),
            torch.from_numpy(weights),
        )

    def collate_chunks(self, chunks: Sequence[tuple[int, int]]) -> PaddedSequenceBatch:
        starts, lengths = np.asarray(chunks, dtype=np.int64).T
        offsets = np.arange(lengths.max())
        valid = offsets < lengths[:, None]
        # Point padding at the chunk's first row so even the last chunk stays in bounds.
        rows = starts[:, None] + np.where(valid, offsets, 0)
        raw, targets, weights = self.dataset.read_rows(rows)
        features = self.standardizer.transform(raw)
        features[~valid] = 0
        targets[~valid] = 0
        weights[~valid] = 0
        return PaddedSequenceBatch(
            features=torch.from_numpy(np.ascontiguousarray(features)),
            targets=torch.from_numpy(np.ascontiguousarray(targets)),
            weights=torch.from_numpy(weights),
            mask=torch.from_numpy(valid.astype(np.float32)),
            lengths=torch.from_numpy(lengths.copy()),
        )


@dataclass(frozen=True, slots=True)
class PaddedSequenceBatch:
    """Right-padded batch of variable-length contiguous trajectory sequences."""

    features: torch.Tensor  # [B, T, 32] float32
    targets: torch.Tensor  # [B, T, 28] float32
    weights: torch.Tensor  # [B, T] float32
    mask: torch.Tensor  # [B, T] float32 (1.0 valid, 0.0 pad)
    lengths: torch.Tensor  # [B] int64


def collate_sequence_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> PaddedSequenceBatch:
    """Pad variable-length sequence chunks to the batch maximum length and build validity masks."""
    batch_size = len(batch)
    lengths = [int(item[0].shape[0]) for item in batch]
    max_len = max(lengths)

    features = torch.zeros((batch_size, max_len, INPUT_DIM), dtype=torch.float32)
    targets = torch.zeros((batch_size, max_len, TARGET_DIM), dtype=torch.float32)
    weights = torch.zeros((batch_size, max_len), dtype=torch.float32)
    mask = torch.zeros((batch_size, max_len), dtype=torch.float32)

    for i, (feat, tgt, wgt) in enumerate(batch):
        length = lengths[i]
        features[i, :length] = feat
        targets[i, :length] = tgt
        weights[i, :length] = wgt
        mask[i, :length] = 1.0

    return PaddedSequenceBatch(
        features=features,
        targets=targets,
        weights=weights,
        mask=mask,
        lengths=torch.tensor(lengths, dtype=torch.int64),
    )
