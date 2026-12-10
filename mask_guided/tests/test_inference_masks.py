import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from inference import load_reliability_mask, match_reliability_masks, process_image


class InferenceMaskTests(unittest.TestCase):
    def test_directory_matches_stems_and_diagnoses_missing_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            inputs = [Path("wet.jpg"), Path("glass.tiff")]
            white = Image.new("L", (5, 5), 255)
            white.save(folder / "wet.png")
            with self.assertRaisesRegex(FileNotFoundError, "glass.tiff"):
                match_reliability_masks(inputs, folder)
            white.save(folder / "glass.png")
            self.assertEqual(match_reliability_masks(inputs, folder),
                             {image: folder / f"{image.stem}.png" for image in inputs})
            self.assertEqual(match_reliability_masks(inputs, folder / "wet.png"),
                             dict.fromkeys(inputs, folder / "wet.png"))

    def test_process_image_aligns_mask_and_preserves_legacy_call(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, mask = folder / "wet.png", folder / "reliability.png"
            Image.new("RGB", (11, 9), (30, 35, 40)).save(source)
            values = np.linspace(0, 65535, 11 * 9, dtype=np.uint16).reshape(9, 11)
            Image.fromarray(values).save(mask)
            args = SimpleNamespace(seed=231, tile=False, tile_stride=8, tile_size=16, steps=50)
            pipeline = Mock()
            pipeline.run.side_effect = lambda **kwargs: kwargs["lq"] * 2 - 1
            process_image(source, folder, torch.nn.Identity(), pipeline, args, torch.device("cpu"), ToTensor())
            self.assertNotIn("reliability_mask", pipeline.run.call_args.kwargs)
            args.mask_strength = 1.0
            process_image(source, folder, torch.nn.Identity(), pipeline, args, torch.device("cpu"), ToTensor(), mask)
            received = pipeline.run.call_args.kwargs
            self.assertEqual(received["mask_strength"], 1.0)
            self.assertEqual(received["reliability_mask"].shape[-2:], received["lq"].shape[-2:])
            expected = torch.zeros(1, 1, 16, 16)
            expected[0, 0, :9, :11] = torch.from_numpy(values.astype(np.float32) / 65535)
            torch.testing.assert_close(received["reliability_mask"], expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "expected"):
                load_reliability_mask(mask, 9, 11)


if __name__ == "__main__":
    unittest.main()
