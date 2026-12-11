"""Train a learned fusion map or one-pass student and select its best development checkpoint."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .losses import FrozenVGGFeatures, feature_matching_loss, paired_feature_samples, spatial_drifting_loss
from .images import read_rgb, as_tensors, crop as aligned_crop, loss_values, atomic_json, atomic_save, quantize
from .models import FUSION_VARIANTS, VARIANTS, build
from .blend import fixed_blend


def low_frequency(delta, sigma):
    n = 2 * int(np.ceil(3 * sigma)) + 1
    return cv2.GaussianBlur(delta, (n, n), sigma, borderType=cv2.BORDER_REFLECT_101)


def model_inputs(wet, stage, diffusion, variant, sigma):
    images = [wet, stage]
    if variant in FUSION_VARIANTS:
        if diffusion is None:
            raise ValueError(f'{variant} requires the full-resolution D50 image')
        images.append(diffusion)
    if any(x.shape != wet.shape or x.dtype != np.uint8 for x in images) or wet.ndim != 3 or wet.shape[2] != 3:
        raise ValueError('Expected aligned HWC uint8 RGB images')
    if variant in FUSION_VARIANTS:
        images.append(low_frequency(diffusion.astype(np.float32) - stage, sigma))
    return images


def load_frame(pair, cache, variant, sigma, training):
    name = pair['id']
    wet = read_rgb(pair['input'])
    stage = read_rgb(cache / 'stage1' / f'{name}.png')
    diff = read_rgb(cache / 'diffur3_50' / f'{name}_output.png') if variant in FUSION_VARIANTS else None
    inputs = model_inputs(wet, stage, diff, variant, sigma)
    target = read_rgb(pair['gt'])
    if target.shape != wet.shape or min(target.shape[:2]) < 8:
        raise ValueError(f'Expected aligned RGB images at least 8 pixels wide and high for {name}')
    frames = inputs + [target]
    if training and variant.startswith('teacher_'):
        teacher_path = cache / 'fixed_10' / f'{name}.png'
        if teacher_path.is_file():
            teacher = read_rgb(teacher_path)
        else:
            diffusion10 = read_rgb(cache / 'diffur3_10' / f'{name}_output.png')
            if diffusion10.shape != stage.shape:
                raise ValueError(f'Unaligned D10 teacher input for {name}')
            teacher = fixed_blend(stage, diffusion10)
        if teacher.shape != wet.shape:
            raise ValueError(f'Unaligned teacher target for {name}')
        frames.append(teacher)
    return frames


def reconstruction(pred, target):
    color, edge = loss_values(pred, target)
    return color + 0.1 * edge


@torch.inference_mode()
def validation(model, pairs, cache, variant, sigma, device):
    model.eval()
    losses = defaultdict(list)
    for pair in pairs:
        *inputs, target = as_tensors(load_frame(pair, cache, variant, sigma, False), device)
        losses[pair['scene']].append(reconstruction(model(*inputs), target).item())
    value = float(np.mean([np.mean(group) for group in losses.values()]))
    if not np.isfinite(value):
        raise FloatingPointError('Nonfinite validation loss')
    model.train()
    return value


def load_predictor(out, device, expected_variant=None):
    out = Path(out)
    checkpoint = torch.load(out / 'best.pt' if out.is_dir() else out, map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    if expected_variant is not None and cfg['variant'] != expected_variant:
        raise ValueError(f"Expected {expected_variant} checkpoint, found {cfg['variant']}")
    model = build(cfg['variant'], cfg['width']).to(device).eval()
    model.load_state_dict(checkpoint['model'])

    @torch.inference_mode()
    def predict(wet, stage, diffusion=None):
        inputs = model_inputs(wet, stage, diffusion, cfg['variant'], cfg['sigma'])
        rgb = quantize(model(*as_tensors(inputs, device)))[0]
        return rgb.permute(1, 2, 0).contiguous().cpu().numpy()
    return predict


@contextmanager
def single_writer(out):
    # The server's POSIX lock is released even when Slurm kills a process.
    with (out / 'train.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train(manifest, cache, out, variant, seed, steps, device, *, crop=256, val_every=1000,
          width=32, feature_positions=256, random_features=False, sigma=8.0):
    manifest, cache, out = Path(manifest), Path(cache), Path(out)
    if variant not in VARIANTS or min(steps, val_every, width) < 1 or crop < 8 or feature_positions < 2 or sigma <= 0:
        raise ValueError('Invalid study training configuration')
    data = manifest.read_bytes()
    split = json.loads(data)
    training, val = split['train_pairs'], split['val_pairs']
    if split.get('split_kind') != 'development' or not training or not val:
        raise ValueError('Training requires a nonempty development manifest')
    ids = [p['id'] for p in training + val]
    if len(ids) != len(set(ids)) or {p['scene'] for p in training} & {p['scene'] for p in val}:
        raise ValueError('Duplicate images or shared scenes across development partitions')
    cache_meta = cache / 'cache_metadata.json'
    identity = json.loads(cache_meta.read_text()).get('identity') if cache_meta.exists() else None
    cache_id = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    files = sha256()
    for training_partition, pairs in ((True, training), (False, val)):
        for p in pairs:
            name = p['id']
            paths = [Path(p['input']), Path(p['gt']), cache / 'stage1' / f'{name}.png']
            if variant in FUSION_VARIANTS:
                paths.append(cache / 'diffur3_50' / f'{name}_output.png')
            if training_partition and variant.startswith('teacher_'):
                teacher_path = cache / 'fixed_10' / f'{name}.png'
                paths.append(teacher_path if teacher_path.is_file() else cache / 'diffur3_10' / f'{name}_output.png')
            for path in paths:
                st = path.stat()
                files.update(json.dumps([str(path), st.st_size, st.st_mtime_ns]).encode())
    cfg = dict(variant=variant, seed=seed, steps=steps, crop=crop, val_every=val_every, width=width,
               feature_positions=feature_positions, random_features=random_features, sigma=sigma,
               learning_rate=0.0003, teacher_rgb_weight=0.5, aux_weight=0.01, teacher_sigma=8.0,
               cache=str(cache.resolve()), cache_identity_sha256=cache_id, input_file_stamps_sha256=files.hexdigest(),
               manifest_sha256=sha256(data).hexdigest(),
               source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    with single_writer(out):
        return _train_locked(cfg, training, val, cache, out, torch.device(device))


def _train_locked(cfg, training, val, cache, out, device):
    variant, seed, steps = cfg['variant'], cfg['seed'], cfg['steps']
    last_path, best_path = out / 'last.pt', out / 'best.pt'
    config_path = out / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError(f'Run configuration changed. Choose a fresh output directory: {out}')
    atomic_json(config_path, cfg)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cv2.setNumThreads(2)
    model = build(variant, cfg['width']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    start, best, best_step = 0, float('inf'), 0
    best_state, history = None, []
    training_seconds = validation_seconds = peak_mib = 0.
    if last_path.exists():
        snap = torch.load(last_path, map_location='cpu', weights_only=True)
        if snap['config'] != cfg:
            raise ValueError('Checkpoint belongs to a different experiment')
        model.load_state_dict(snap['model'])
        opt.load_state_dict(snap['optimizer'])
        best_state, best, best_step = snap['best_state'], snap['best_score'], snap['best_step']
        start, history = snap['step'], snap['history']
        training_seconds, validation_seconds, peak_mib = snap['cost']
        del snap
    mode = variant.rsplit('_', 1)[-1]
    feature_net = None
    if mode in ('feature', 'drift') and start < steps:
        feature_net = FrozenVGGFeatures(untrained=cfg['random_features']).to(device).eval()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    order_epoch = None
    train_start = time.perf_counter()
    for step in range(start + 1, steps + 1):
        epoch, pos = divmod(step - 1, len(training))
        if epoch != order_epoch:
            order = list(range(len(training)))
            random.Random(f'{seed}:images:{epoch}').shuffle(order)
            order_epoch = epoch
        pair = training[order[pos]]
        images = load_frame(pair, cache, variant, cfg['sigma'], True)
        tensors = as_tensors(aligned_crop(images, cfg['crop'], seed, step), device)
        teacher = tensors.pop() if variant.startswith('teacher_') else None
        target = tensors.pop()
        opt.zero_grad(set_to_none=True)
        pred = model(*tensors)
        loss = reconstruction(pred, target)
        if teacher is not None:
            loss = loss + cfg['teacher_rgb_weight'] * F.l1_loss(pred, teacher)
        if feature_net is not None:
            with torch.no_grad():
                target_features = feature_net(target)
            rng = torch.Generator().manual_seed(seed + step * 100003)
            gen, clean = paired_feature_samples(feature_net(pred), target_features, cfg['feature_positions'], rng)
            auxiliary = feature_matching_loss(gen, clean) if mode == 'feature' else spatial_drifting_loss(gen, clean)
            loss = loss + cfg['aux_weight'] * auxiliary
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite {variant} training loss at update {step}')
        loss.backward()
        opt.step()
        if step % cfg['val_every'] and step != steps:
            continue
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        training_seconds += time.perf_counter() - train_start
        before = time.perf_counter()
        score = validation(model, val, cache, variant, cfg['sigma'], device)
        validation_seconds += time.perf_counter() - before
        if device.type == 'cuda':
            peak_mib = max(peak_mib, torch.cuda.max_memory_allocated(device) / 2**20)
        history.append(dict(step=step, train_crop_loss=loss.item(), validation_score=score))
        if score < best:
            best, best_step = score, step
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        atomic_save(last_path, dict(config=cfg, step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                                    best_step=best_step, best_score=best, best_state=best_state, history=history,
                                    cost=(training_seconds, validation_seconds, peak_mib)))
        print(f'{variant} seed {seed} update {step}/{steps} val={score:.6f} best={best:.6f}', flush=True)
        train_start = time.perf_counter()
    assert best_state is not None
    if start != steps or not best_path.exists():
        atomic_save(best_path, dict(config=cfg, step=best_step, model=best_state, validation_score=best))
    report = dict(variant=variant, seed=seed, steps=steps, best_step=best_step, validation_score=best,
                  training_seconds=training_seconds, validation_seconds=validation_seconds,
                  wall_seconds=training_seconds + validation_seconds,
                  timing_scope='Timed training loop plus full-frame validations. Excludes initialization, cache generation, writes and lost uncheckpointed updates.',
                  peak_allocated_mib=peak_mib if device.type == 'cuda' else None,
                  device=str(device), train_images=len(training), val_images=len(val),
                  parameters=sum(p.numel() for p in model.parameters()), history=history)
    atomic_json(out / 'training.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'cache', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    for opt, default in [('seed', 302), ('steps', 6000), ('crop', 256), ('val-every', 1000), ('width', 32), ('feature-positions', 256)]:
        parser.add_argument('--' + opt, type=int, default=default)
    parser.add_argument('--sigma', type=float, default=8.0)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--random-features', action='store_true', help='Synthetic smoke tests only')
    train(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
