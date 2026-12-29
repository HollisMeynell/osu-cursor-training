import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset_v2 import DatasetV2, digest


class DatasetLoadingTests(unittest.TestCase):
    def test_verified_and_cached_masks_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = root / "frozen"
            frozen.mkdir()
            score = dict(score_id="s", map_key="m", md5="d", group="g")
            hashes = {}
            for part in ("train", "validation", "holdout"):
                path = frozen / (part + ".json")
                path.write_text(json.dumps([score] if part == "train" else []))
                hashes[path.name] = digest(path)
            (frozen / "summary.json").write_text(json.dumps(dict(manifest_sha256="a", sha256=hashes)))
            rows = np.zeros((2, 73), dtype="<f4")
            rows[:, :2] = 10
            rows[1, 3] = 1
            rows.tofile(root / "steps.bin")
            (root / "sequences.jsonl").write_text(json.dumps(dict(
                **score, first=0, stop=2, start=0, end=20, object_first=0, object_stop=1)))
            (root / "events.jsonl").write_text(json.dumps(dict(
                score_id="s", object=0, kind="Circle", at=1, time=20,
                valid=False, arrival=None, press=None)))
            (root / "rejected.jsonl").touch()
            meta = dict(schema="cursor-v2.4", stride=292, rows=2, manifest="a", frozen=hashes,
                        split="train", full=True, scores=1, step_ms=32, positions=1,
                        velocities=0, events=1, arrivals=0, presses=0,
                        sha256={p.name: digest(p) for p in root.iterdir() if p.is_file()})
            (root / "meta.json").write_text(json.dumps(meta))
            verified = DatasetV2(root, frozen)
            self.assertEqual(verified.note_mask.tolist(), [False, True])
            verified.save_mask()
            with patch("dataset_v2.digest", side_effect=AssertionError):
                with patch.object(DatasetV2, "events", side_effect=AssertionError):
                    cached = DatasetV2(root, verify=False)
                    np.testing.assert_array_equal(cached.note_mask, verified.note_mask)
                    del cached
                verified.mask_path.unlink()
                legacy = DatasetV2(root, verify=False)
                np.testing.assert_array_equal(legacy.note_mask, verified.note_mask)
                self.assertTrue(legacy.mask_path.exists())
                del legacy, verified
            (root / "events.jsonl").write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                DatasetV2(root, frozen)
