"""Small CPU checks of the production fusion, training, and inference paths."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image
import torch

from fusion.blend import fixed_blend, linear_blend
from fusion.losses import spatial_drifting_loss
from fusion.models import FUSION_VARIANTS, STUDENT_VARIANTS, build
from fusion.predict import run
from fusion.train import load_predictor, train


class FusionTests(unittest.TestCase):
    def test_frozen_split(self):
        base = Path(__file__).resolve().parents[1] / 'fusion' / 'splits'
        for name, counts in (('development',(1536,72)), ('official_test',(0,277))):
            with (base/f'{name}.csv').open() as f:
                rows = list(csv.DictReader(f))
            scenes = []
            for partition,count in zip(('train','val'),counts):
                selected = [r['id'] for r in rows if r['partition']==partition]
                self.assertEqual(len(selected),count)
                self.assertEqual(len(set(selected)),count)
                scenes.append({n.split('-')[0] for n in selected})
            self.assertFalse(scenes[0] & scenes[1])

    def test_blend_scales(self):
        a = np.full((61,55,3), 120, np.uint8)
        d = a.copy()
        d[30,27] = 180
        delta = (d.astype(float)-a)
        low = cv2.GaussianBlur(delta,(49,49),8,borderType=cv2.BORDER_REFLECT_101)
        np.testing.assert_array_equal(fixed_blend(a,d), np.rint(a+low+.5*(delta-low)).astype(np.uint8))
        np.testing.assert_array_equal(fixed_blend(a,a+12), a+12)
        np.testing.assert_array_equal(linear_blend(a,a+12), a+6)
        with self.assertRaises(ValueError):
            fixed_blend(a,d[1:])

    def test_models_and_drift_gradients(self):
        torch.set_num_threads(1)
        x,a,d = (torch.rand(1,3,17,19) for _ in range(3))
        broad = .3*(d-a)
        for method in FUSION_VARIANTS:
            y = build(method,2)(x,a,d,broad)
            torch.testing.assert_close(y, d if method=='diffusion_residual' else .5*(a+d))
        for method in STUDENT_VARIANTS:
            self.assertEqual(build(method,2)(x,a).shape, a.shape)
        features = torch.randn(1,8,5,requires_grad=True)
        spatial_drifting_loss(features,torch.randn_like(features)).backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_training_and_deployment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root/'cache'
            for part in ('stage1','diffur3_10','diffur3_50'):
                (cache/part).mkdir(parents=True)
            manifest = dict(split_kind='development',train_pairs=[],val_pairs=[])
            rng = np.random.default_rng(302)
            for i, split in enumerate(('train','val')):
                name = f'{i:03}-001'
                wet = rng.integers(20,190,(27,29,3),dtype=np.uint8)
                a,d,gt = wet+5,wet+8,wet+10
                for path,img in [(root/f'{name}.png',wet),(root/f'gt_{name}.png',gt),
                                 (cache/'stage1'/f'{name}.png',a),(cache/'diffur3_10'/f'{name}_output.png',d),
                                 (cache/'diffur3_50'/f'{name}_output.png',d)]:
                    Image.fromarray(img).save(path)
                manifest[split+'_pairs'].append(dict(id=name,scene=f'{i:03}',input=str(root/f'{name}.png'),gt=str(root/f'gt_{name}.png')))
            manifest_path = root/'split.json'
            manifest_path.write_text(json.dumps(manifest))
            for method in ('two_map','teacher_supervised'):
                weights = root/method
                result = train(manifest_path,cache,weights,method,302,2,'cpu',crop=16,val_every=1,width=2)
                self.assertEqual(result['steps'],2)
                self.assertTrue((weights/'best.pt').is_file())
                with self.assertRaisesRegex(ValueError,'checkpoint'):
                    load_predictor(weights,'cpu',expected_variant='unrelated')
                pred = load_predictor(weights,'cpu')
                self.assertEqual(pred(wet,a,d if method=='two_map' else None).shape,wet.shape)
            for folder in ('diffur3_10','diffur3_50'):
                for path in (cache/folder).glob('*.png'):
                    path.unlink()
            run('teacher_supervised',root/'prediction','cpu',manifest=manifest_path,cache=cache,
                checkpoint=root/'teacher_supervised'/'best.pt')
            self.assertTrue((root/'prediction'/'001-001.png').is_file())


if __name__ == '__main__':
    unittest.main()
