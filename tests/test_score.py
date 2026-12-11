import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fusion.evaluate import score


class MetricAggregationTest(unittest.TestCase):
    def test_unequal_scene_sizes_and_keypoint_counts(self):
        class CountMatcher:
            def extract(self, image):
                return int(image[0, 0, 0])

            def match_features(self, query, reference):
                return {'unique_reference_inliers': query, 'reference_keypoints': reference}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'utils').mkdir()
            (root / 'utils/common.py').write_text(
                'def calculate_psnr(a,b,**kw): return float(a[0,0,0])\n'
                'def calculate_ssim(a,b,**kw): return float(a[0,0,0]) / 10\n')
            pairs = []
            for i, (scene, inliers, total) in enumerate([('a', 1, 2), ('a', 8, 8), ('b', 2, 20)]):
                name = f'{scene}-{i}'
                reference = np.full((16, 16, 3), total, dtype=np.uint8)
                pred = np.full_like(reference, inliers)
                if scene == 'b':
                    pred[:, 8:] = 240
                gt = root / f'ref-{name}.png'
                Image.fromarray(reference).save(gt)
                Image.fromarray(pred).save(root / f'{name}.png')
                pairs.append(dict(id=name, scene=scene, gt=str(gt)))
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'val_pairs': pairs}))
            with patch('fusion.evaluate.SIFTMatcher', CountMatcher):
                summary = score(manifest, root, root / 'scores', root, 'cpu', skip_lpips=True)
            with (root / 'scores/per_image.csv').open() as f:
                edges = [float(r['sobel_x1000']) for r in csv.DictReader(f)]
            self.assertAlmostEqual(summary['y_psnr'], 11 / 3)
            self.assertAlmostEqual(summary['y_ssim'], 11 / 30)
            self.assertAlmostEqual(summary['sift_pct'], 50)
            self.assertAlmostEqual(summary['sobel_x1000'], ((edges[0] + edges[1]) / 2 + edges[2]) / 2)
            self.assertNotAlmostEqual(summary['sobel_x1000'], sum(edges) / 3)
            self.assertNotIn('lpips_alex', summary)
            self.assertEqual((summary['images'], summary['scenes']), (3, 2))


if __name__ == '__main__':
    unittest.main()
