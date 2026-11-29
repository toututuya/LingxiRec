import hashlib
import tempfile
import unittest
from pathlib import Path

from lingxirec.data.prepare import restore


class DataRestoreTests(unittest.TestCase):
    def test_reuse_verified_file_without_source(self):
        content = b"official split\n"
        digest = hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "input").mkdir()
            (base / "input/split").write_bytes(content)
            self.assertTrue(restore("split", digest, base / "dest", base / "input"))
            self.assertFalse(restore("split", digest, base / "dest", base / "missing"))
            self.assertEqual((base / "dest/split").read_bytes(), content)

    def test_bad_source_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            (base / "input").mkdir()
            (base / "dest").mkdir()
            (base / "input/split").write_bytes(b"partial download")
            (base / "dest/split").write_bytes(b"previous version")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore("split", "0" * 64, base / "dest", base / "input")
            self.assertEqual((base / "dest/split").read_bytes(), b"previous version")
