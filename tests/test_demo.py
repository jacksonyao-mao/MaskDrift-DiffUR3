import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class DemoTest(unittest.TestCase):
    def test_crop_to_comparison_image(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            result = subprocess.run([sys.executable, str(root / "demo.py"), "--out", tmp],
                                    cwd=tmp, capture_output=True, text=True, check=True)
            self.assertIn("RGB mean absolute error", result.stdout)
            for filename, expected in [("fixed.png", (192, 192)),
                                       ("comparison.png", (960, 220))]:
                with Image.open(dest / filename) as image:
                    self.assertEqual(image.size, expected)
                    self.assertEqual(image.mode, "RGB")
