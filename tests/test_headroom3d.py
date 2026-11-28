import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_headroom3d import reference_matches


class ReferenceFingerprintTest(unittest.TestCase):
    def test_preserve_evidence_across_git_newlines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            lf = b'{\n  "peak": 0.15\n}\n'
            forms = (lf, lf.replace(b"\n", b"\r\n"))
            for original in forms:
                expected = hashlib.sha256(original).hexdigest()
                for checkout in forms:
                    path.write_bytes(checkout)
                    self.assertTrue(reference_matches(path, expected))
                    path.write_bytes(checkout.replace(b"0.15", b"0.16"))
                    self.assertFalse(reference_matches(path, expected))
