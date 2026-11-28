import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.linear_data3d import exclusive_output, verified_prediction


class PilotTests(unittest.TestCase):
    def test_busy_directory_is_rejected_and_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with exclusive_output(out):
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    with exclusive_output(out):
                        pass
            with exclusive_output(out):
                pass

    def test_foreign_prediction_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "seed0"
            directory.mkdir()
            file = directory / "500000.npy"
            file.write_bytes(b"original")
            data = {"config":{"seed":0,"data_config":{"budget":5000}},
                    "predictions":{"500000":{"sha256":hashlib.sha256(file.read_bytes()).hexdigest()}}}
            (directory / "training.json").write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(verified_prediction(file,0,500000,{"budget":5000}),data["predictions"]["500000"]["sha256"])
            file.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "Prediction"):
                verified_prediction(file,0,500000,{"budget":5000})

