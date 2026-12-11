import unittest
import numpy as np

from gate.masks import estimate_mask, region_metrics


class GateMaskTests(unittest.TestCase):
    def test_identical_estimates_are_fully_reliable(self):
        rgb = np.random.default_rng(302).random((24, 24, 3), dtype=np.float32)
        actual = estimate_mask(rgb, rgb, "cross", {"color": .3, "gradient": .2})
        np.testing.assert_array_equal(actual, np.ones(rgb.shape[:2]))

    def test_filter_ignores_stage_one(self):
        wet = np.zeros((32, 32, 3), dtype=np.float32)
        wet[:, 16:] = 1
        scales = dict(edge=.3, variance=.1, residual=.1)
        first = estimate_mask(wet, wet, "filter", scales)
        second = estimate_mask(wet, 1-wet, "filter", scales)
        np.testing.assert_array_equal(first, second)
        self.assertLess(first[16,16], first[16,2])

    def test_region_masks_use_reference_only_for_evaluation(self):
        image = np.zeros((24, 24, 3), dtype=np.float32)
        clean = region_metrics(image, image, image)
        self.assertEqual(clean["reliable_coverage"], 1)
        self.assertEqual(clean["reliable_gt_mae"], 0)
        self.assertIsNone(clean["corrupted_psnr"])
