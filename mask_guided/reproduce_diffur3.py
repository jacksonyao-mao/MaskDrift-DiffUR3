"""Run the released DiffUR3 baseline and evaluate it on local RDRF-testing."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

WORKSPACE = Path(__file__).resolve().parent
REPO = WORKSPACE / "DiffUR3"
TEST = WORKSPACE / "RDRF" / "RDRF-testing"
WEIGHTS = REPO / "pretrained_models"
os.environ.setdefault("TORCH_HOME", str(WORKSPACE / ".cache" / "diffur3" / "torch"))
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, str(REPO))

import torch
from PIL import Image
from torchvision.transforms import ToTensor

import evaluate
import inference
from model.config import Config


def valid_image(path: Path, size: tuple[int, int]) -> bool:
    try:
        with Image.open(path) as image:
            if image.size != size or image.mode != "RGB":
                return False
            image.verify()
        return True
    except (OSError, SyntaxError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "output" / "diffur3_rdrf")
    parser.add_argument("--limit", type=int, help="Use the first N test inputs for a smoke run.")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    inference_args = argparse.Namespace(
        input=str(TEST / "LQ"),
        config=str(REPO / "configs" / "inference.yaml"),
        ckpt_stage1=str(WEIGHTS / "stage1.pth"),
        ckpt_stage2=str(WEIGHTS / "stage2.pt"),
        sd_ckpt=str(WEIGHTS / "v2-1_512-ema-pruned.ckpt"),
        fidelity_ckpt=str(WEIGHTS / "fidelity_encoder.pt"),
        device="cuda",
        seed=231,
        steps=50,
        tile=True,
        tile_size=640,
        tile_stride=320,
    )
    device = inference.validate_args(inference_args)
    inputs = inference.list_inputs(Path(inference_args.input))[: args.limit]
    if not inputs or (args.limit is None and len(inputs) != 277):
        raise ValueError(f"Expected 277 official test inputs, found {len(inputs)}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    local_changes = subprocess.check_output(
        ["git", "-C", str(REPO), "diff", "HEAD", "--", "*.py", "configs"], text=True
    )
    settings = {
        "diffur3_commit": commit,
        "source_diff_sha256": sha256(local_changes.encode()).hexdigest() if local_changes else None,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "attention": Config.attn_mode.name,
        "settings": vars(inference_args),
    }
    settings_path = output / "run_config.json"
    if settings_path.is_file():
        prior = json.loads(settings_path.read_text(encoding="utf-8"))
        if prior != settings:
            raise RuntimeError(f"Use an empty output folder for these settings: {output}")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    pending = []
    for path in inputs:
        with Image.open(path) as image:
            size = image.size
        if not (
            valid_image(output / "stage1" / path.name, size)
            and valid_image(output / f"{path.stem}_output.png", size)
        ):
            pending.append(path)
    done = len(inputs) - len(pending)
    print(f"{done}/{len(inputs)} restored images verified at {output}", flush=True)
    if pending:
        inference.seed_everything(inference_args.seed)
        stage1, pipeline = inference.build_pipeline(inference_args, device)
        transform = ToTensor()
        start = time.perf_counter()
        for completed, path in enumerate(pending, start=1):
            image_start = time.perf_counter()
            inference.process_image(path, output, stage1, pipeline, inference_args, device, transform)
            seconds = time.perf_counter() - image_start
            remaining = (len(pending) - completed) * (time.perf_counter() - start) / completed
            print(f"{done + completed}/{len(inputs)} {path.name} {seconds:.1f}s, "
                  f"ETA {remaining / 60:.1f} min", flush=True)
        del stage1, pipeline
        torch.cuda.empty_cache()

    if args.skip_evaluation:
        return

    gt = str(TEST / "GT")
    results = {}
    for label, directory in (("Stage I", output / "stage1"), ("DiffUR3", output)):
        if len(evaluate.list_images(directory)) != len(inputs):
            raise RuntimeError(f"Use an output folder with exactly {len(inputs)} images for evaluation.")
        psnr, ssim, pairs = evaluate.evaluate_psnr_ssim(directory, gt)
        lpips, lpips_pairs = evaluate.evaluate_lpips(directory, gt)
        if pairs != len(inputs) or lpips_pairs != len(inputs):
            raise RuntimeError(f"{label} matched {pairs} PSNR/SSIM and {lpips_pairs} LPIPS pairs.")
        results[label] = {"images": pairs, "Y-PSNR": psnr, "Y-SSIM": ssim, "LPIPS-Alex": lpips}
        print(f"{label}: {pairs} images, PSNR {psnr:.2f}, SSIM {ssim:.4f}, LPIPS {lpips:.4f}", flush=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
