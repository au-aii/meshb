import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.linear_data3d import digest
from scripts.portable_student3d import restore_design
from scripts.transfer_model3d import ConditionalMeshModel


class DeploymentCheckpointTest(unittest.TestCase):
    def test_restore_verified_bytes_and_preserve_existing_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "holdout_f1" / "models" / "improved_0"
            directory.mkdir(parents=True)
            original = root / "model.pt"
            model = ConditionalMeshModel()
            metric = torch.arange(24, dtype=torch.float32).reshape(3, 8)
            model.load_state_dict({"metric": metric})
            torch.save(model.state_dict(), original)
            expected = digest(original)
            model_file = Path(__file__).resolve().parents[1] / "scripts/transfer_model3d.py"
            manifest = directory / "training.json"
            manifest.write_text(json.dumps({"config": {"device": "cpu", "model": digest(model_file)},
                                            "model_hash": expected}))
            freeze = {"models": {"improved_0": expected}, "predictions": {"improved_0": digest(manifest)}}
            (root / "holdout_f1/freeze.json").write_text(json.dumps(freeze))
            archive = root / "holdout_f1/portable_students.json"
            record = {"original": expected, "metric": metric.tolist()}
            spec = {"models": {"improved_0": record}}
            # Corrupt only the metric; the signed-off fingerprint is still the original one.
            record["metric"][0][0] += 1
            archive.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "Restored bytes differ"):
                restore_design(root)
            self.assertFalse((directory / "model.pt").exists())

            record["metric"] = metric.tolist()
            archive.write_text(json.dumps(spec))
            saved = restore_design(root)
            self.assertEqual(saved.read_bytes(), original.read_bytes())
            self.assertEqual(restore_design(root), saved)
            saved.write_bytes(b"pre-existing contents")
            with self.assertRaisesRegex(ValueError, "Existing deployment checkpoint differs"):
                restore_design(root)
            self.assertEqual(saved.read_bytes(), b"pre-existing contents")
