"""Restore a single image or all evaluation views in a prepared manifest."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .blend import fixed_blend, linear_blend


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def save(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, format='PNG')


def blend_cli(argv):
    p = argparse.ArgumentParser(description='Blend two aligned RGB files, using the original two-band rule by default.')
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--diffusion', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--alpha', type=float, help='Use a constant scalar blend instead of the two-band rule')
    a = p.parse_args(argv)
    stage, d = rgb(a.stage), rgb(a.diffusion)
    save(fixed_blend(stage,d) if a.alpha is None else linear_blend(stage,d,a.alpha), a.out)


def predictor(method, ckpt, alpha, device):
    if method == 'input':
        return lambda x,a,d:x
    if method == 'stage1':
        return lambda x,a,d:a
    if method.startswith('diffur3_'):
        return lambda x,a,d:d
    if method.startswith('fixed_'):
        return lambda x,a,d:fixed_blend(a,d)
    if method.startswith('half_'):
        return lambda x,a,d:linear_blend(a,d,.5)
    if method == 'global_50':
        if alpha is None:
            raise ValueError('global_50 needs a validation-calibrated --alpha')
        return lambda x,a,d:linear_blend(a,d,alpha)
    from .train import load_predictor
    if ckpt is None:
        raise ValueError(f'{method} needs --checkpoint pointing at its best.pt')
    return load_predictor(ckpt, device, expected_variant=method)


def run(method, out, device='cuda', manifest=None, cache=None, wet=None, stage=None, diffusion=None,
        checkpoint=None, alpha=None):
    from .models import FUSION_VARIANTS
    pred = predictor(method,checkpoint,alpha,device)
    if method in FUSION_VARIANTS or method == 'global_50':
        steps = 50
    elif method.split('_')[0] in ('half','fixed','diffur3'):
        steps = int(method.split('_')[-1])
    else:
        steps = None
    def restore(w, a, d, output):
        uses_wet = method == 'input' or method in FUSION_VARIANTS or method.startswith(('clean_', 'teacher_'))
        uses_stage = method != 'input' and not method.startswith('diffur3_')
        files = [(w,uses_wet,'wet'), (a,uses_stage,'stage'), (d,steps is not None,'diffusion')]
        for path, needed, label in files:
            if needed and path is None:
                raise ValueError(f'{method} requires a {label} image')
        save(pred(*(rgb(path) if needed else None for path,needed,_ in files)), output)
    if manifest is None:
        return restore(wet,stage,diffusion,out)
    if cache is None and method != 'input':
        raise ValueError('Batch prediction needs --cache')
    for pair in json.loads(Path(manifest).read_text(encoding='utf8'))['val_pairs']:
        name = pair['id']
        a = Path(cache)/'stage1'/f'{name}.png' if cache else None
        d = Path(cache)/f'diffur3_{steps}'/f'{name}_output.png' if steps else None
        restore(pair['input'], a, d, Path(out)/f'{name}.png')


def main(argv=None):
    from .models import VARIANTS
    static = ['input', 'stage1','global_50'] + [f'{s}_{k}' for s in ('half','fixed','diffur3') for k in (1,10,50)]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', required=True, choices=static+list(VARIANTS))
    p.add_argument('--out', type=Path, required=True, help='PNG file, or directory with --manifest')
    for name in ('manifest','cache','wet','stage','diffusion','checkpoint'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--alpha',type=float)
    p.add_argument('--device',default='cuda')
    run(**vars(p.parse_args(argv)))
