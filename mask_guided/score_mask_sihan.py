"""Score the local official RDRF mask panel with Sihan's original CPU metric kernels.

Use --phase baselines to score E0/E1/E2 while GPU experiments are running.
Use --phase complete once all E3 records exist. Each image-method score is cached.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "mask_guided"
DEST = OUT / "sihan_comparison"
BASE = ROOT / "output" / "diffur3_rdrf"
DATA = ROOT / "RDRF" / "RDRF-testing"
STUDY = ROOT / "partner_handoff" / "cs302_complete_study"
REPO = ROOT / "DiffUR3"

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "diffur3" / "torch"))
sys.path.insert(0, str(STUDY))

import cv2
import numpy as np
import torch

from drift_experiment import study_score as scoring
from drift_experiment.evaluate import read_rgb
from mask_experiment_utils import region_metrics

CORE = ("y_psnr", "y_ssim", "lpips_alex", "sobel_luma_l1", "sift_coverage_pct")
REGIONS = ("reliable_gt_mae", "reliable_sobel_mae", "reliable_input_change",
           "corrupted_psnr", "reliable_coverage", "corrupted_coverage")
LOWER = {"sobel_luma_l1", "lpips_alex", "reliable_gt_mae", "reliable_sobel_mae",
         "reliable_input_change"}
REPEATS = {"E0": "static", "E1": "static", "E2": "D231", "E3": "D231"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_panel(methods):
    plan = read_json(OUT / "protocol.json")
    baseline = read_json(BASE / "run_config.json")["settings"]
    for key, baseline_key, expected in (("diffusion_seed", "seed", 231), ("steps", "steps", 50),
                                        ("tile_size", "tile_size", 640), ("tile_stride", "tile_stride", 320)):
        if plan[key] != expected or baseline[baseline_key] != expected:
            raise ValueError(f"Unmatched mask and baseline configuration for {key}")
    names = plan["test_images"]
    if sorted(names) != sorted(p.name for p in (DATA / "LQ").glob("*.png")):
        raise ValueError("Official input directory and frozen protocol differ")
    pairs = [dict(input=str(DATA / "LQ" / name), gt=str(DATA / "GT" / (name.split("-")[0] + ".png")),
                  id=Path(name).stem, scene=name.split("-")[0]) for name in names]
    scoring.validate_manifest(dict(split_kind="official_test", train_pairs=[], val_pairs=pairs), True)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate official image ID")
    if "E3" in methods:
        selected = read_json(OUT / "selection.json")["selected"]
        for pair in pairs:
            row = read_json(OUT / "test" / "records" / (pair["id"] + ".json"))
            if (row["image"], row["scene"], row["method"], row["lambda"]) != (
                    pair["id"] + ".png", pair["scene"], selected["method"], selected["lambda"]):
                raise ValueError(f"E3 record differs from selected configuration for {pair['id']}")
    return pairs


def evaluator_identity():
    files = [Path(__file__), ROOT / "mask_experiment_utils.py", REPO / "utils" / "common.py",
             *(STUDY / "drift_experiment" / name for name in ("study_score.py", "evaluate.py", "downstream_v2.py"))]
    import lpips
    weights = [Path(os.environ["TORCH_HOME"]) / "hub" / "checkpoints" / "alexnet-owt-7be5be79.pth",
               Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"]
    identity = dict(sources={p.relative_to(ROOT).as_posix(): scoring.digest(p) for p in files},
                    weights={p.name: scoring.digest(p) for p in weights}, packages=scoring.versions(),
                    device="cpu", opencv=cv2.__version__, torch_threads=torch.get_num_threads())
    return identity


def score_images(db, pairs, methods, identity):
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    engines = scoring.metric_setup(REPO, "cpu")
    db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    rows = []
    last_gt_path = None
    for idx, pair in enumerate(pairs, 1):
        name = pair["id"]
        wet_path, gt_path = Path(pair["input"]), Path(pair["gt"])
        paths = {"E0": wet_path, "E1": BASE / "stage1" / wet_path.name,
                 "E2": BASE / (name + "_output.png"), "E3": OUT / "test" / (name + "_output.png")}
        wet_hash = scoring.digest(wet_path)
        if gt_path != last_gt_path:
            gt_hash = scoring.digest(gt_path)
            last_gt_path = gt_path
            gt = gt_float = gt_features = None
        wet = wet_float = None
        with db:
            for method in methods:
                path = paths[method]
                pred_hash = wet_hash if method == "E0" else scoring.digest(path)
                key = signature + gt_hash + wet_hash + pred_hash
                cached = db.execute("SELECT value FROM scores WHERE key=?", (key,)).fetchone()
                if cached:
                    values = json.loads(cached[0])
                else:
                    if gt is None:
                        gt = read_rgb(gt_path)
                        gt_float = gt.astype(np.float32) / 255
                        gt_features = engines[-1].extract(gt)
                    if wet is None:
                        wet = read_rgb(wet_path)
                        wet_float = wet.astype(np.float32) / 255
                    pred = wet if method == "E0" else read_rgb(path)
                    values = scoring.measure(pred, gt, gt_features, path, engines)
                    count = values["reference_keypoints"]
                    values["sift_coverage_pct"] = 100 * values["unique_matches"] / count if count else None
                    region = region_metrics(pred.astype(np.float32) / 255, wet_float, gt_float)
                    values.update({key: region[key] for key in REGIONS})
                    db.execute("INSERT OR REPLACE INTO scores VALUES (?,?)",
                               (key, json.dumps(values, allow_nan=False)))
                rows.append(dict(method=method, replicate=REPEATS[method], scene=pair["scene"],
                                 image=name, **values))
        if idx == 1 or idx % 10 == 0 or idx == len(pairs):
            print(f"Scored {idx}/{len(pairs)} images for {','.join(methods)}", flush=True)
    return rows


def mean_defined(items, metric):
    values = [r[metric] for r in items if r[metric] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows, methods):
    _, _, scenes, summary = scoring.aggregate(rows, CORE)
    grouped = scoring.group(rows, ("method", "scene"))
    for row in scenes:
        items = grouped[row["method"], row["scene"]]
        for metric in REGIONS:
            row[metric] = mean_defined(items, metric)
    per_method = scoring.group(rows, ("method",))
    scene_methods = scoring.group(scenes, ("method",))
    for row in summary:
        method = row["method"]
        if (row["images"], row["scenes"], row["replicates"]) != (277, 91, 1):
            raise ValueError(f"Panel incomplete for {method}")
        for metric in REGIONS:
            row[metric + "_scene_mean"] = mean_defined(scene_methods[method,], metric)
            row[metric + "_image_mean"] = mean_defined(per_method[method,], metric)
    contrasts = []
    specs = [("E1", "E0"), ("E2", "E1"), ("E3", "E2"), ("E3", "E1")]
    for method, reference in specs:
        if method not in methods or reference not in methods:
            continue
        for metric in (*CORE, *REGIONS[:4]):
            diffs = []
            for scene in sorted({r["scene"] for r in scenes}):
                cand = grouped[method, scene]
                ref = grouped[reference, scene]
                if [r["image"] for r in cand] != [r["image"] for r in ref]:
                    raise ValueError(f"Unpaired panel in {method}/{reference}/{scene}")
                if metric == "sift_coverage_pct":
                    a, b = (scoring.metric_means(group, [metric])[metric] for group in (cand, ref))
                    if a is not None and b is not None:
                        diffs.append(a - b)
                else:
                    valid = [(a[metric], b[metric]) for a, b in zip(cand, ref)
                             if a[metric] is not None and b[metric] is not None]
                    if valid:
                        # Match the partner's order: average views in each arm, then subtract.
                        diffs.append(float(np.mean([a for a, _ in valid]) - np.mean([b for _, b in valid])))
            out = scoring.delta_summary(diffs, metric, draws=10000, seed=302)
            out["improved_scenes"] = sum(x < 0 if metric in LOWER else x > 0 for x in diffs)
            contrasts.append(dict(method=method, reference=reference, **out))
    return scenes, summary, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["baselines", "complete"], default="complete")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    methods = list(REPEATS) if args.phase == "complete" else ["E0", "E1", "E2"]
    pairs = verify_panel(methods)
    folder = DEST if args.phase == "complete" else DEST / "baseline_only"
    folder.mkdir(parents=True, exist_ok=True)
    cache = DEST / "cache"
    cache.mkdir(exist_ok=True)
    identity = evaluator_identity()
    db = sqlite3.connect(cache / "scores.sqlite3", timeout=90)
    try:
        rows = score_images(db, pairs, methods, identity)
    finally:
        db.close()
    scenes, summary, contrasts = summarize(rows, methods)
    for filename, data in (("per_image", rows), ("per_scene", scenes),
                           ("summary", summary), ("paired_contrasts", contrasts)):
        scoring.write_table(folder / (filename + ".csv"), data)
    selected = read_json(OUT / "selection.json")["selected"] if "E3" in methods else None
    scoring.write_json(folder / "scoring_protocol.json", dict(
        phase=args.phase, images=277, scenes=91, rows=len(rows), mask_selection=selected,
        methods={m: REPEATS[m] for m in methods}, diffusion_steps=50, diffusion_seeds=[231],
        training_seeds=[], bootstrap_draws=10000, bootstrap_seed=302,
        image_manifest_sha256=scoring.digest(OUT / "protocol.json"), evaluator=identity,
        grouping="One row per method and official image. Pair images, average within scenes, "
                 "then give each scene equal weight. CIs are 95% percentile scene bootstrap "
                 "intervals conditional on the single seed, unadjusted for multiple comparisons.",
        metrics="Y-PSNR/Y-SSIM: original BGR kernels, no crop. RGB LPIPS AlexNet, full resolution. "
                "Sobel on signed normalized luminance, valid 3x3 support, x/y absolute error averaged. "
                "SIFT: native RGB-to-gray, 2000 features, BF-L2 Lowe ratio < 0.75, <=3-pixel identity "
                "displacement. Pool unique inlier/reference-keypoint counts within each scene.",
        regions="Fixed proxy from wet vs clean RGB MAE, Gaussian sigma 2: reliable <=0.03, "
                "corrupted >0.1. Exclude undefined regions from paired comparisons. "
                "Region Sobel uses mask_experiment_utils.py reflected-boundary kernel.",
    ))
    print(f"Saved verified {args.phase} panel to {folder}", flush=True)


if __name__ == "__main__":
    main()
