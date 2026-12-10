"""Calibrate, validate and evaluate the proposal's frozen internal-mask baseline."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "DiffUR3"
OUT = ROOT / "output" / "mask_guided"
TRAIN = ROOT / "RDRF" / "RDRF-training"
TEST = ROOT / "RDRF" / "RDRF-testing"
BASELINE = ROOT / "output" / "diffur3_rdrf"
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "diffur3" / "torch"))
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(REPO))

import cv2
import lpips
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import ToTensor
from torchvision.utils import save_image

import inference
from utils.common import calculate_psnr, calculate_ssim
from mask_experiment_utils import discrepancy_signals, filtering_signals, estimate_mask, region_metrics


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255


def valid_png(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError):
        return False


def atomic_png(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.png")
    Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)).save(temp)
    temp.replace(path)


def protocol():
    path = OUT / "protocol.json"
    if path.exists():
        return read_json(path)
    scenes = sorted(p.stem for p in (TRAIN / "GT").glob("*.png"))
    rng = random.Random(302)
    validation = sorted(rng.sample(scenes, 24))
    calibration = [scene for scene in scenes if scene not in validation]
    def one_per_scene(ids):
        return [rng.choice(sorted((TRAIN / "LQ").glob(scene + "-*.png"))).name for scene in ids]
    plan = {
        "seed": 302,
        "train_scenes": calibration,
        "validation_scenes": validation,
        "calibration_images": one_per_scene(calibration),
        "validation_images": one_per_scene(validation),
        "test_images": sorted(p.name for p in (TEST / "LQ").glob("*.png")),
        "mask_methods": ["cross", "filter"],
        "strengths": [0.5, 1.0, 2.0],
        "smoothing_sigma_pixels": 2.0,
        "diffusion_seed": 231, "steps": 50, "tile_size": 640, "tile_stride": 320,
        "selection": {
            "max_psnr_drop_db": 0.05,
            "max_lpips_increase": 0.002,
            "objective": "mean of reliable GT MAE and reliable signed Sobel MAE ratios to E2",
            "fallback": "best positive-strength candidate by objective if none passes fidelity constraints",
            "compare_against_zero": True,
        },
        "evaluation_proxy": {
            "definition": "Gaussian sigma 2 of mean RGB absolute X-GT difference",
            "reliable_max": 0.03, "corrupted_min": 0.1,
            "human_verified": False,
        },
        "validation_note": "24 whole scenes held out of mask calibration; released DiffUR3 weights were trained by authors on the official training split.",
    }
    save_json(path, plan)
    return plan


def verify_manifest(plan):
    sources = ["mask_experiment.py", "mask_experiment_utils.py",
               "DiffUR3/model/controlnet.py", "DiffUR3/model/cldm.py",
               "DiffUR3/pipeline/pipeline.py", "DiffUR3/utils/sampler.py", "DiffUR3/inference.py"]
    manifest = {
        "protocol_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "sources": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    path = OUT / "manifest.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("Experiment settings/source changed. Use a new experiment directory.")
    save_json(path, manifest)


def build():
    args = argparse.Namespace(
        config=str(REPO / "configs" / "inference.yaml"),
        ckpt_stage1=str(REPO / "pretrained_models" / "stage1.pth"),
        ckpt_stage2=str(REPO / "pretrained_models" / "stage2.pt"),
        sd_ckpt=str(REPO / "pretrained_models" / "v2-1_512-ema-pruned.ckpt"),
        fidelity_ckpt=str(REPO / "pretrained_models" / "fidelity_encoder.pt"),
    )
    inference.seed_everything(231)
    stage1, pipeline = inference.build_pipeline(args, torch.device("cuda"))
    for model in (stage1, pipeline.cldm, pipeline.fidelity_encoder):
        model.requires_grad_(False).eval()
    return stage1, pipeline


def tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).cuda()


@torch.inference_mode()
def stage1_image(model, input_path, path):
    if not valid_png(path):
        x = tensor(read_rgb(input_path))
        h, w = x.shape[-2:]
        a = model(inference.pad_to_multiples_of(x, 8, "reflect")).clamp(0, 1)
        atomic_png(a[0, :, :h, :w].permute(1, 2, 0).cpu().numpy(), path)
    return read_rgb(path)


@torch.inference_mode()
def restore(pipeline, x, a, mask, strength, path):
    h, w = x.shape[:2]
    xt = inference.pad_to_multiples_of(tensor(x), 8)
    at = inference.pad_to_multiples_of(tensor(a), 8)
    mt = None
    if mask is not None:
        mt = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).unsqueeze(0).cuda()
        mt = inference.pad_to_multiples_of(mt, 8)
    inference.seed_everything(231)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = pipeline.run(
        xt, at, steps=50, tiled=True, tile_size=640, tile_stride=320,
        fidelity_input=xt, reliability_mask=mt, mask_strength=strength,
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    memory = torch.cuda.max_memory_allocated() / 1024**3
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.png")
    save_image((result[:, :, :h, :w] + 1) / 2, temp)
    temp.replace(path)
    del result, xt, at, mt
    torch.cuda.empty_cache()
    return {"diffusion_and_decode_seconds": seconds, "peak_allocated_gib": memory}


def calibrate(plan, stage1):
    path = OUT / "scales.json"
    if path.exists():
        return read_json(path)
    samples = defaultdict(list)
    for i, name in enumerate(plan["calibration_images"], 1):
        x = read_rgb(TRAIN / "LQ" / name)
        a = stage1_image(stage1, TRAIN / "LQ" / name, OUT / "stage1_training" / name)
        for key, value in (discrepancy_signals(x, a) | filtering_signals(x)).items():
            samples[key].append(value[::8, ::8].reshape(-1))
        if i % 24 == 0:
            print(f"Calibration {i}/192", flush=True)
    scales = {key: float(np.percentile(np.concatenate(values), 95)) for key, values in samples.items()}
    save_json(path, scales)
    return scales


def score(pred, x, gt, perceptual):
    bgr_pred = np.rint(pred[..., ::-1] * 255).astype(np.uint8)
    bgr_gt = np.rint(gt[..., ::-1] * 255).astype(np.uint8)
    with torch.inference_mode():
        lp = float(perceptual(tensor(pred) * 2 - 1, tensor(gt) * 2 - 1).item())
    values = region_metrics(pred, x, gt)
    values.update(
        psnr=float(calculate_psnr(bgr_pred, bgr_gt, 0, test_y_channel=True)),
        ssim=float(calculate_ssim(bgr_pred, bgr_gt, 0, test_y_channel=True)),
        rgb_psnr=float(calculate_psnr(bgr_pred, bgr_gt, 0, test_y_channel=False)),
        lpips=lp,
    )
    return {k: v if v is None or math.isfinite(v) else None for k, v in values.items()}


def average(rows):
    keys = rows[0]["metrics"].keys()
    return {
        key: float(np.mean([r["metrics"][key] for r in rows if r["metrics"][key] is not None]))
        if any(r["metrics"][key] is not None for r in rows) else None
        for key in keys
    }


def run_image(name, data, stage1, pipeline, method, strength, scales, destination, perceptual):
    record = destination / "records" / (Path(name).stem + ".json")
    result_path = destination / (Path(name).stem + "_output.png")
    if record.exists() and valid_png(result_path):
        cached = read_json(record)
        if cached["image"] != name or cached["method"] != method or cached["lambda"] != strength:
            raise ValueError(f"Cached configuration mismatch at {record}")
        return cached
    x = read_rgb(data / "LQ" / name)
    gt = read_rgb(data / "GT" / (name.split("-")[0] + ".png"))
    cache = BASELINE / "stage1" / name if data == TEST else OUT / "stage1_training" / name
    a = stage1_image(stage1, data / "LQ" / name, cache)
    mask = None
    started = time.perf_counter()
    if method != "baseline":
        mask = estimate_mask(x, a, method, scales, sigma=2)
    mask_seconds = time.perf_counter() - started
    if mask is not None:
        atomic_png(mask, destination / "masks" / name)
    timing = restore(pipeline, x, a, mask, strength, result_path)
    row = {
        "image": name, "scene": name.split("-")[0],
        "method": method, "lambda": strength, "mask_seconds": mask_seconds,
        "timing_excludes_cached_stage1": True, **timing,
        "metrics": score(read_rgb(result_path), x, gt, perceptual),
    }
    save_json(record, row)
    return row


def zero_check(pipeline):
    checks = []
    for name in ("001-001.png", "045-003.png", "091-010.png"):
        path = OUT / "zero_check" / name
        x, a = read_rgb(TEST / "LQ" / name), read_rgb(BASELINE / "stage1" / name)
        if not valid_png(path):
            restore(pipeline, x, a, np.full(x.shape[:2], 0.8, dtype=np.float32), 0, path)
        expected = read_rgb(BASELINE / (Path(name).stem + "_output.png"))
        actual = read_rgb(path)
        difference = float(np.max(np.abs(expected - actual)))
        checks.append({"image": name, "max_abs_difference_8bit": difference * 255, "exact": difference == 0})
    save_json(OUT / "zero_check.json", checks)
    if len(checks) != 3 or not all(item["exact"] for item in checks):
        raise RuntimeError("Lambda=0 differs from the previously reproduced original baseline")
    print(f"Lambda=0 bit-exact for {len(checks)} images", flush=True)


def validate(plan, scales, stage1, pipeline, perceptual):
    settings = [("baseline", 0.0)]
    settings += [(m, s) for m in plan["mask_methods"] for s in plan["strengths"]]
    table = []
    for method, strength in settings:
        destination = OUT / "validation" / f"{method}_{strength:g}"
        rows = []
        for i, name in enumerate(plan["validation_images"], 1):
            rows.append(run_image(name, TRAIN, stage1, pipeline, method, strength, scales, destination, perceptual))
            print(f"Validation {method} lambda={strength:g} {i}/24 {name}", flush=True)
        table.append({"method": method, "lambda": strength, "images": len(rows), **average(rows)})
        save_json(OUT / "validation_metrics.json", table)
    base = table[0]
    for row in table[1:]:
        row["preservation_ratio"] = 0.5 * (
            row["reliable_gt_mae"] / base["reliable_gt_mae"]
            + row["reliable_sobel_mae"] / base["reliable_sobel_mae"]
        )
        row["passes_fidelity_constraints"] = (
            row["psnr"] >= base["psnr"] - 0.05 and row["lpips"] <= base["lpips"] + 0.002
        )
    candidates = [r for r in table[1:] if r["passes_fidelity_constraints"]]
    selected = min(candidates or table[1:], key=lambda r: (r["preservation_ratio"], r["lambda"], r["method"]))
    selection = {
        "selected": selected,
        "baseline": base,
        "validation_supports_improvement": bool(selected["passes_fidelity_constraints"] and selected["preservation_ratio"] < 1),
        "best_including_abstention_lambda": selected["lambda"] if selected["passes_fidelity_constraints"] and selected["preservation_ratio"] < 1 else 0,
        "selection_used_only_validation": True,
    }
    save_json(OUT / "validation_metrics.json", table)
    save_json(OUT / "selection.json", selection)
    return selection


def summarize_test(plan, perceptual):
    selected_rows = [read_json(OUT / "test" / "records" / (Path(n).stem + ".json")) for n in plan["test_images"]]
    baseline_rows = []
    for name in plan["test_images"]:
        path = OUT / "baseline_metrics" / (Path(name).stem + ".json")
        if path.exists():
            row = read_json(path)
        else:
            x = read_rgb(TEST / "LQ" / name)
            gt = read_rgb(TEST / "GT" / (name.split("-")[0] + ".png"))
            pred = read_rgb(BASELINE / (Path(name).stem + "_output.png"))
            row = {"image": name, "scene": name.split("-")[0], "metrics": score(pred, x, gt, perceptual)}
            save_json(path, row)
        baseline_rows.append(row)
    scenes = sorted({r["scene"] for r in baseline_rows})
    rng = np.random.default_rng(302)
    bootstrap = rng.integers(0, len(scenes), size=(5000, len(scenes)))
    intervals = {}
    for key in selected_rows[0]["metrics"]:
        sums, counts = [], []
        for scene in scenes:
            delta = [new["metrics"][key] - old["metrics"][key]
                     for old, new in zip(baseline_rows, selected_rows)
                     if old["scene"] == scene and old["metrics"][key] is not None and new["metrics"][key] is not None]
            sums.append(sum(delta))
            counts.append(len(delta))
        denominators = np.array(counts)[bootstrap].sum(axis=1)
        draws = np.array(sums)[bootstrap].sum(axis=1) / np.maximum(denominators, 1)
        draws = draws[denominators > 0]
        intervals[key] = {
            "paired_mean_delta": sum(sums) / sum(counts) if sum(counts) else None,
            "scene_bootstrap_95ci": np.quantile(draws, [.025, .975]).tolist() if len(draws) else None,
        }
    report = {
        "images": len(selected_rows), "scenes": len(scenes),
        "baseline": average(baseline_rows), "mask_guided": average(selected_rows),
        "paired_differences": intervals, "region_metrics_use_fixed_gt_proxy": True,
        "detection_status": "awaiting human annotations",
    }
    save_json(OUT / "test_metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def benchmark(plan, selected, scales, stage1, pipeline):
    rows = []
    for name in plan["validation_images"][:3]:
        for method, strength in (("baseline", 0.0), (selected["method"], selected["lambda"])):
            folder = OUT / "benchmark" / method / Path(name).stem
            record = folder / "timing.json"
            if record.exists():
                rows.append(read_json(record))
                continue
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            x = read_rgb(TRAIN / "LQ" / name)
            xt = tensor(x)
            with torch.inference_mode():
                a = stage1(inference.pad_to_multiples_of(xt, 8, "reflect")).clamp(0, 1)
            atomic_png(a[0].permute(1, 2, 0).cpu().numpy(), folder / "stage1.png")
            stage1_peak = torch.cuda.max_memory_allocated() / 1024**3
            del a, xt
            a = read_rgb(folder / "stage1.png")
            mask = None if method == "baseline" else estimate_mask(x, a, method, scales, 2)
            timing = restore(pipeline, x, a, mask, strength, folder / "result.png")
            torch.cuda.synchronize()
            row = {
                "image": name, "method": method, "lambda": strength,
                "end_to_end_seconds": time.perf_counter() - started,
                "peak_allocated_gib": max(stage1_peak, timing["peak_allocated_gib"]),
                "includes": "image load, uncached Stage I, PNG roundtrip, mask, condition encoders, 50 steps, decode and PNG output",
            }
            save_json(record, row)
            rows.append(row)
    save_json(OUT / "benchmark.json", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["prepare", "validate", "test", "all"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = protocol()
    verify_manifest(plan)
    started = time.time()
    status = {"phase": "starting", "pid": os.getpid(), "started_unix": started}
    try:
        save_json(OUT / "status.json", status)
        stage1, pipeline = build()
        status["phase"] = "lambda_zero_check"
        save_json(OUT / "status.json", status)
        zero_check(pipeline)
        status["phase"] = "calibration"
        save_json(OUT / "status.json", status)
        scales = calibrate(plan, stage1)
        if args.phase == "prepare":
            status["phase"] = "prepared"
            return
        perceptual = lpips.LPIPS(net="alex").cuda().eval().requires_grad_(False)
        if args.phase in ("all", "validate"):
            status["phase"] = "validation"
            save_json(OUT / "status.json", status)
            selection = validate(plan, scales, stage1, pipeline, perceptual)
        else:
            selection = read_json(OUT / "selection.json")
        if args.phase == "validate":
            status["phase"] = "validated"
            return
        selected = selection["selected"]
        status["phase"] = "benchmark"
        save_json(OUT / "status.json", status)
        benchmark(plan, selected, scales, stage1, pipeline)
        status["phase"] = "test"
        save_json(OUT / "status.json", status)
        for i, name in enumerate(plan["test_images"], 1):
            row = run_image(name, TEST, stage1, pipeline, selected["method"], selected["lambda"], scales, OUT / "test", perceptual)
            print(f"Test {i}/277 {name} {row['diffusion_and_decode_seconds']:.1f}s", flush=True)
        status["phase"] = "evaluation"
        save_json(OUT / "status.json", status)
        summarize_test(plan, perceptual)
        status["phase"] = "complete"
    except Exception as exc:
        status.update(phase="failed", error=repr(exc))
        raise
    finally:
        status["updated_unix"] = time.time()
        save_json(OUT / "status.json", status)


if __name__ == "__main__":
    main()
