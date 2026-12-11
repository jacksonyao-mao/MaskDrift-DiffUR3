"""Reproduce the complete fixed, learned and student panel from slide 9."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .models import FUSION_VARIANTS, STUDENT_VARIANTS
from .prepare import prepare

STATIC = ('input','stage1','diffur3_10','diffur3_50','half_10','half_50','global_50','fixed_10','fixed_50')
FOLLOWUP = ('diffur3_1','fixed_1')


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path('external/DiffUR3'))
    p.add_argument('--out',type=Path,default=Path('runs/fusion'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--train-seeds',type=int,nargs='+',default=[302,303,304])
    p.add_argument('--diffusion-seeds',type=int,nargs='+',default=[231,232,233])
    p.add_argument('--steps',type=int,default=6000,help='Training updates per fit')
    p.add_argument('--val-every',type=int,default=1000)
    p.add_argument('--methods',nargs='+',choices=STATIC+FUSION_VARIANTS+STUDENT_VARIANTS,
                   default=STATIC+FUSION_VARIANTS+STUDENT_VARIANTS)
    p.add_argument('--include-one-step',action='store_true',help='Also run the terminal-timestep follow-up')
    p.add_argument('--skip-lpips',action='store_true',help='Offline diagnostic only; does not reproduce slide LPIPS')
    p.add_argument('--keep-predictions',action='store_true',help='Retain full-resolution predicted images for each fit')
    a = p.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    methods = list(dict.fromkeys([*a.methods, *(FOLLOWUP if a.include_one_step else ())]))
    def cache(split, seed):
        return out/'cache'/split/f'd{seed}'
    def checkpoint(method, seed):
        return out/'training'/f't{seed}'/method
    def cache_images(manifest, folder, seed, steps, training=False):
        flags = [sys.executable,'-m','fusion','cache','--repo',str(a.repo),'--checkpoints',str(a.checkpoints),
                 '--manifest',str(manifest),'--cache-root',str(folder),'--seed',str(seed),'--device',a.device,'--resume']
        flags += ['--steps',*map(str,sorted(steps))] if steps else ['--stage1-only']
        if training:
            flags.append('--cache-train-diffusion')
        subprocess.run(flags,check=True)

    from .blend import calibrate
    from .train import train
    from .predict import run
    from .evaluate import score
    from .images import atomic_json

    learned = [m for m in methods if m in FUSION_VARIANTS+STUDENT_VARIANTS]
    dev = out/'development.json'
    alpha = None
    if learned or 'global_50' in methods:
        prepare(a.data,'development',dev)
        dcache = cache('development',231)
        needs50 = any(m in FUSION_VARIANTS or m=='global_50' for m in methods)
        needs10 = any(m.startswith('teacher_') for m in learned)
        cache_images(dev,dcache,231,{k for k,b in ((50,needs50),(10,needs10)) if b},True)
        if 'global_50' in methods:
            alpha = calibrate(json.loads(dev.read_text())['val_pairs'],dcache)
            atomic_json(out/'global.json',{'alpha':alpha})
        for method, seed in itertools.product(learned, a.train_seeds):
            train(dev,dcache,checkpoint(method,seed),method,seed,a.steps,a.device,val_every=a.val_every)

    test = out/'official_test.json'
    prepare(a.data,'official_test',test)
    def steps_for(m):
        if m in FUSION_VARIANTS or m == 'global_50':
            return 50
        return int(m.split('_')[-1]) if m.split('_')[0] in ('diffur3','half','fixed') else None
    wanted = {s for m in methods if (s:=steps_for(m)) is not None}
    seeds = list(dict.fromkeys(a.diffusion_seeds))
    if methods != ['input']:
        for seed in (seeds if wanted else seeds[:1]):
            cache_images(test,cache('official_test',seed),seed,wanted)

    all_rows = []
    for m in methods:
        train_seeds = list(dict.fromkeys(a.train_seeds)) if m in learned else [None]
        diffusion_seeds = seeds if steps_for(m) else [None]
        for t, d in itertools.product(train_seeds,diffusion_seeds):
            tag = '_'.join(s for s in (f't{t}' if t is not None else '', f'd{d}' if d is not None else '') if s) or 'shared'
            folder = out/'metrics'/m/tag
            folder.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=out) as tmp:
                images = out/'predictions'/m/tag if a.keep_predictions else Path(tmp)
                run(m, images, a.device, manifest=test, cache=cache('official_test', d if d is not None else seeds[0]),
                    checkpoint=checkpoint(m,t) if t is not None else None, alpha=alpha)
                result = score(test,images,folder,a.repo,a.device,a.skip_lpips)
            all_rows.append(dict(method=m,replicate=tag,**result))
            write_csv(out/'replicates.csv',all_rows)
            print(f'{m} {tag}: {result}', flush=True)
    means = []
    for m in methods:
        reps = [r for r in all_rows if r['method']==m]
        row = dict(method=m,replicates=len(reps),images=reps[0]['images'],scenes=reps[0]['scenes'])
        for k in ('y_psnr','y_ssim','lpips_alex','sobel_x1000','sift_pct'):
            values = [r[k] for r in reps if r.get(k) is not None]
            row[k] = sum(values)/len(values) if values else None
        means.append(row)
    write_csv(out/'summary.csv',means)
    print(out/'summary.csv')
