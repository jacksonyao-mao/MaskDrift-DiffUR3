import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from gate.figures import edge_error, failure_crop, texture_window, validation_mask
from gate.masks import region_metrics


class GateFigureTests(unittest.TestCase):
    def test_signed_edges_and_tie_break(self):
        reference = np.zeros((256, 384, 3), np.uint8)
        self.assertEqual(texture_window(reference), (128, 0, 256))
        reference[:, 330:] = 255
        self.assertEqual(texture_window(reference), (128, 0, 256))
        self.assertGreater(edge_error(255-reference, reference), edge_error(reference, reference))

    def test_regions_use_wet_reference(self):
        gt = np.zeros((32, 32, 3), np.float32)
        pred = np.full_like(gt, 0.1)
        reliable = region_metrics(pred, gt, gt)
        self.assertEqual(reliable['reliable_coverage'], 1)
        self.assertAlmostEqual(reliable['reliable_gt_mae'], 0.1, places=6)
        self.assertEqual(reliable['reliable_sobel_mae'], 0)
        self.assertIsNone(reliable['corrupted_psnr'])
        corrupted = region_metrics(pred, np.ones_like(gt), gt)
        self.assertEqual(corrupted['corrupted_coverage'], 1)
        self.assertIsNone(corrupted['reliable_sobel_mae'])
        self.assertAlmostEqual(corrupted['corrupted_psnr'], 20, places=5)

    def test_mask_and_ranked_crop_writers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp, data, base = root/'run', root/'data', root/'baseline'
            a = np.zeros((256, 384, 3), np.uint8)
            a[:, 260:] = 255
            def put(path, array):
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
            put(data/'RDRF-training/input/008-029.png', a)
            put(exp/'validation/filter_0.5/masks/008-029.png', a[..., 0])
            validation_mask(data, exp, root)
            self.assertTrue((root/'validation-mask.png').is_file())
            for name, guided in [('001-001', a), ('002-001', 255-a)]:
                put(data/f'RDRF-testing/gt/{name[:3]}.png', a)
                put(base/f'{name}_output.png', a)
                put(exp/f'test/{name}_output.png', guided)
            info = failure_crop(data, base, exp, ['001-001.png', '002-001.png'], root)
            self.assertEqual(info['image'], '002-001')
            self.assertLess(info['gain'], 0)
            self.assertEqual((info['left'], info['top'], info['side']), (128, 0, 256))
            self.assertEqual(json.loads((root/'gate-failure.json').read_text()), info)
            self.assertTrue((root/'gate-failure.png').is_file())


if __name__ == '__main__':
    unittest.main()
