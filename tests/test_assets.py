import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.prepare_assets import unpack_pairs


class PrepareAssetsTests(unittest.TestCase):
    def test_resolves_nested_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "set.zip", "w") as z:
                z.writestr("release/RDRF-training/LQ/001-001.png", b"input fixture")
                z.writestr("release/RDRF-training/GT/001.png", b"reference fixture")
            destination = root / "data" / "RDRF-training"
            unpack_pairs(root / "set.zip", destination)
            self.assertEqual((destination / "LQ/001-001.png").read_bytes(), b"input fixture")
            self.assertEqual((destination / "GT/001.png").read_bytes(), b"reference fixture")
            with self.assertRaises(FileExistsError):
                unpack_pairs(root / "set.zip", destination)

    def test_rejects_archive_path_outside_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "set.zip", "w") as z:
                z.writestr("../outside", b"invalid")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
                unpack_pairs(root / "set.zip", root / "data")
            self.assertFalse((root / "outside").exists())
