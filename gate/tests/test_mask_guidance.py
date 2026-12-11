import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F

from model.controlnet import Gate
from pipeline.pipeline import Pipeline
from utils.sampler import SpacedSampler


class MaskGuidanceTests(unittest.TestCase):
    def test_disabled_gate_reproduces_pretrained_computation_exactly(self):
        gate = Gate()
        self.assertEqual(set(gate.state_dict()), {"mlp.0.weight", "mlp.2.weight"})
        x = torch.ones(1, 4, 1, 3)
        a = x * 2
        # Saturating the sigmoid catches an accidental clamp/logit on the baseline path.
        with torch.no_grad():
            for weight in gate.parameters():
                weight.fill_(1)
            alpha = gate.mlp(torch.cat((x, a), dim=1))
            self.assertTrue((alpha == 1).all())
            expected = (x * (1 - alpha), a * alpha)
            for mask, strength in [(None, 1.0), (x[:, :1], 0.0)]:
                actual = gate(x, a, mask, strength)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_gate_bias_direction_and_neutral_value(self):
        gate = Gate()
        x = torch.ones(1, 4, 1, 3)
        with torch.no_grad():
            for weight in gate.parameters():
                weight.fill_(0.15)
            x_base, a_base = gate(x, x)
            mask = torch.tensor([[[[0.0, 0.5, 1.0]]]])
            x_guided, a_guided = gate(x, x, mask, 2.0)
        expected = torch.sigmoid(torch.logit(a_base, eps=1e-6) + 2.0 * (1 - 2 * mask))
        torch.testing.assert_close(a_guided, expected)
        torch.testing.assert_close(x_guided[..., 1], x_base[..., 1])
        self.assertTrue((x_guided[..., 0] < x_base[..., 0]).all())
        self.assertTrue((x_guided[..., 2] > x_base[..., 2]).all())

    def test_pipeline_resizes_full_mask_for_both_modes(self):
        cldm = Mock()
        pipeline = Pipeline(cldm, Mock(), fidelity_encoder=None, device="cpu")
        image = torch.zeros(2, 3, 16, 24)
        mask = torch.zeros(2, 1, 16, 24)
        mask[0, :, 2:12, 4:11] = 1
        mask[1, :, 8:, 12:] = 1
        expected = F.interpolate(mask, (2, 3), mode="bilinear", align_corners=False, antialias=True)
        with patch("pipeline.pipeline.SpacedSampler") as factory:
            for tiled in (False, True):
                with self.subTest(tiled=tiled):
                    cldm.prepare_condition.return_value = {}
                    cldm.prepare_condition_tiled.return_value = ({}, [], [])
                    pipeline.run(image, image, tiled=tiled, tile_size=16, tile_stride=8,
                                 reliability_mask=mask, mask_strength=0.5)
                    condition = factory.return_value.sample.call_args.kwargs["cond"]
                    torch.testing.assert_close(condition["c_mask"], expected)
                    self.assertEqual(condition["mask_strength"], 0.5)
            cldm.prepare_condition.return_value = {}
            pipeline.run(image, image, reliability_mask=mask, mask_strength=0.0)
            condition = factory.return_value.sample.call_args.kwargs["cond"]
            self.assertNotIn("c_mask", condition)
            self.assertNotIn("mask_strength", condition)

    def test_tiled_sampling_crops_both_guidance_branches_at_matching_coordinates(self):
        # Right and bottom windows end at the image edge, off the regular stride.
        coordinates = torch.arange(24, dtype=torch.float32).reshape(1, 1, 4, 6) / 24
        latent = coordinates.expand(-1, 4, -1, -1)
        cond = dict(c_lq=latent, c_stage1=latent + 1, c_txt="positive",
                    c_mask=coordinates, mask_strength=2.0)
        uncond = dict(cond, c_txt="negative", c_mask=1 - coordinates, mask_strength=0.5)

        def predict(tile, timestep, tile_cond):
            positive = tile_cond["c_txt"] == "positive"
            expected = tile[:, :1] if positive else 1 - tile[:, :1]
            torch.testing.assert_close(tile_cond["c_mask"], expected, rtol=0, atol=0)
            torch.testing.assert_close(tile_cond["c_lq"], tile, rtol=0, atol=0)
            torch.testing.assert_close(tile_cond["c_stage1"], tile + 1, rtol=0, atol=0)
            self.assertEqual(tile_cond["mask_strength"], 2.0 if positive else 0.5)
            return tile_cond["c_mask"].expand_as(tile)

        model = Mock(side_effect=predict)
        sampler = SpacedSampler(np.array([0.01, 0.02]))
        actual = sampler.predict_noise_tiled(model, latent, torch.tensor([1]), cond, uncond,
                                            cfg_scale=2.0, tile_size=24, tile_stride=16)
        torch.testing.assert_close(actual, 3 * latent - 1)
        self.assertEqual(model.call_count, 2 * 6)


if __name__ == "__main__":
    unittest.main()
