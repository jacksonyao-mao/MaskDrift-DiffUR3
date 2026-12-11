"""Cache official Stage I and DiffUR³ RGB predictions for development or test images."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone


CHECKPOINT_NAMES = (
    "stage1.pth", "stage2.pt", "fidelity_encoder.pt", "v2-1_512-ema-pruned.ckpt",
)
RUNTIME_FIELDS = (
    "run_id", "split", "id", "method", "steps", "seed", "width", "height",
    "elapsed_seconds", "stage1_seconds", "stage2_seconds", "total_seconds",
    "peak_allocated_mib", "peak_reserved_mib", "resident_allocated_mib",
    "resident_reserved_mib", "combined_peak_allocated_mib", "output",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True, help="Official DiffUR3 checkout.")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[50, 10])
    parser.add_argument("--seed", type=int, default=231)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--tile-stride", type=int, default=320)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true",
                        help="Skip valid PNGs only when cache provenance matches.")
    parser.add_argument("--cache-train-diffusion", action="store_true",
                        help="Also cache full diffusion on training pairs for fusion training.")
    parser.add_argument("--stage1-only", action="store_true", help="Prepare cheap Stage I probe inputs without loading diffusion")
    args = parser.parse_args(argv)
    if args.tile_size <= 0 or args.tile_size % 64:
        parser.error("--tile-size must be a positive multiple of 64")
    if args.tile_stride <= 0 or args.tile_stride > args.tile_size or args.tile_stride % 8:
        parser.error("--tile-stride must be a multiple of 8 in [8, tile-size]")
    if any(value < 1 or value > 1000 for value in args.steps):
        parser.error("--steps values must be between 1 and 1000")
    args.steps = list(dict.fromkeys(args.steps))
    for name in ("manifest", "repo", "checkpoints", "cache_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def file_signature(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_signature(repo):
    required = ("inference.py", "configs/inference.yaml")
    for name in required:
        if not (repo / name).is_file():
            raise FileNotFoundError(repo / name)
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    # Include local code changes even when HEAD has not changed. Include the BPE
    # vocabulary, but do not recursively hash model checkpoints or cached images.
    paths = {repo / "inference.py"}
    for folder in ("model", "pipeline", "utils", "configs"):
        paths.update(path for path in (repo / folder).rglob("*")
                     if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".gz"})
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(repo).as_posix().encode())
        digest.update(b"\0")
        digest.update(sha256_file(path).encode())
    return {"path": str(repo), "git_commit": commit, "source_sha256": digest.hexdigest()}


def read_manifest(path, Image):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = Path(manifest["data_root"]).expanduser()
    if not root.is_absolute():
        root = path.parent / root
    root = root.resolve()
    pairs, identities, seen = [], [], set()
    split_scenes = {"train": set(), "val": set()}
    for split in ("train", "val"):
        entries = manifest.get(f"{split}_pairs")
        evaluation_only = split == "train" and manifest.get("split_kind") in {"official_test", "external_transfer"} and entries == []
        if not isinstance(entries, list) or (not entries and not evaluation_only):
            raise ValueError(f"Manifest must contain a nonempty {split}_pairs list")
        for entry in entries:
            identifier = str(entry["id"])
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", identifier):
                raise ValueError(f"Pair id must be a plain filename stem: {identifier!r}")
            if identifier in seen:
                raise ValueError(f"Pair ids must be globally unique: {identifier}")
            seen.add(identifier)
            scene = str(entry["scene"])
            split_scenes[split].add(scene)
            resolved = {}
            for field in ("input", "gt"):
                source = Path(entry[field]).expanduser()
                resolved[field] = (source if source.is_absolute() else root / source).resolve()
            signatures = {field: file_signature(source) for field, source in resolved.items()}
            with Image.open(resolved["input"]) as source:
                size = source.size
            with Image.open(resolved["gt"]) as target:
                if target.size != size:
                    raise ValueError(f"Input/GT dimensions differ for {identifier}")
            pair = dict(resolved, id=identifier, scene=scene, split=split, size=size)
            pairs.append(pair)
            identities.append({"id": identifier, "scene": scene, "split": split,
                               "size": list(size), **signatures})
    overlap = split_scenes["train"] & split_scenes["val"]
    if overlap:
        raise ValueError(f"Train/validation scenes overlap: {sorted(overlap)[:10]}")
    return pairs, {"manifest": str(path), "manifest_sha256": sha256_file(path),
                   "data_root": str(root), "pairs": identities}


def write_json_atomic(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_metadata(args, dataset_identity, torch, numpy):
    identity = {
        "wrapper_sha256": sha256_file(Path(__file__)),
        "dataset": dataset_identity,
        "upstream": repo_signature(args.repo),
        # These are deliberately labelled stat signatures, not content hashes.
        "checkpoint_stat_signatures": {
            name: file_signature(args.checkpoints / name) for name in CHECKPOINT_NAMES
        },
        "settings": {"seed": args.seed, "tile_size": args.tile_size,
                     "tile_stride": args.tile_stride, "device": args.device,
                     "attention_mode": os.environ.get("ATTN_MODE", "sdp"),
                     "dtype": "float32", "stage1_intermediate": "rounded_uint8_png",
                     "torch": str(torch.__version__), "numpy": str(numpy.__version__)},
    }
    metadata_path = args.cache_root / "cache_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1 or metadata.get("identity") != identity:
            raise ValueError(
                "Cache provenance differs (manifest, source files, repository, checkpoints "
                "or inference settings). Use a separate --cache-root; existing results were not changed."
            )
    else:
        if args.cache_root.exists() and any(args.cache_root.rglob("*.png")):
            raise ValueError("Cache contains PNGs but no provenance metadata; use a new --cache-root")
        args.cache_root.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": 1, "identity": identity, "requests": [],
            "scope": "Released Stage I and complete DiffUR3; no module-ablation checkpoints.",
            "runtime_notes": (
                "Per-image elapsed times include image I/O and synchronized GPU execution, "
                "exclude model construction/loading and metadata validation. Total seconds sum "
                "the latest recorded Stage I time and this diffusion time. Peaks include resident "
                "model weights. Stage I is freed before diffusion model loading. Checkpoints use "
                "path/size/mtime signatures, not byte hashes. Cached outputs are verified as RGB PNGs."
            ),
        }
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    metadata["requests"].append({"run_id": run_id, "steps": args.steps,
                                 "cache_train_diffusion": args.cache_train_diffusion,
                                 "stage1_only": getattr(args, "stage1_only", False),
                                 "resume": args.resume})
    write_json_atomic(metadata_path, metadata)
    return run_id


def valid_png(path, size, Image):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as result:
            if result.format != "PNG" or result.mode != "RGB" or result.size != size:
                return False
            result.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def load_upstream(repo):
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("_official_diffur3_inference", repo / "inference.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {repo / 'inference.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_stage1(upstream, cfg, checkpoints, device):
    model = upstream.instantiate_from_config(cfg.model.stage1)
    model.load_state_dict(upstream.checkpoint_state_dict(
        str(checkpoints / "stage1.pth"), preferred_keys=("params", "state_dict")), strict=True)
    return model.eval().to(device)


def load_diffusion(upstream, cfg, checkpoints, device):
    """The official build_pipeline body, excluding its already-cached Stage I."""
    cldm = upstream.instantiate_from_config(cfg.model.cldm)
    state = upstream.checkpoint_state_dict(
        str(checkpoints / "v2-1_512-ema-pruned.ckpt"), preferred_keys=("state_dict",))
    unused = cldm.load_pretrained_sd(state)
    print(f"Loaded Stable Diffusion 2.1 ({len(unused)} unused checkpoint tensors).", flush=True)
    del state, unused
    gc.collect()
    state = upstream.checkpoint_state_dict(
        str(checkpoints / "stage2.pt"), preferred_keys=("controlnet", "state_dict", "params"))
    cldm.load_controlnet_from_ckpt(state)
    del state
    cldm.eval().to(device)
    fidelity = upstream.instantiate_from_config(cfg.model.fidelity_encoder)
    fidelity.load_state_dict(upstream.checkpoint_state_dict(
        str(checkpoints / "fidelity_encoder.pt"), preferred_keys=("state_dict", "params")), strict=True)
    fidelity.eval().to(device)
    diffusion = upstream.instantiate_from_config(cfg.model.diffusion)
    diffusion.to(device)
    gc.collect()
    return upstream.Pipeline(cldm=cldm, diffusion=diffusion,
                             fidelity_encoder=fidelity, device=str(device))


def synchronized(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def start_measurement(torch, device):
    synchronized(torch, device)
    resident = {"resident_allocated_mib": None, "resident_reserved_mib": None}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        resident = {"resident_allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
                    "resident_reserved_mib": torch.cuda.memory_reserved(device) / 2**20}
    return time.perf_counter(), resident


def finish_measurement(torch, device, measurement):
    synchronized(torch, device)
    start, result = measurement
    result.update(elapsed_seconds=time.perf_counter() - start,
                  peak_allocated_mib=None, peak_reserved_mib=None)
    if device.type == "cuda":
        result.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    return result


def save_png_atomic(image, path):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def compute_stage1(pair, output, model, upstream, torch, numpy, Image, to_tensor, device):
    measurement = start_measurement(torch, device)
    with torch.inference_mode():
        with Image.open(pair["input"]) as source:
            image = to_tensor(source.convert("RGB")).unsqueeze(0).to(device)
        width, height = pair["size"]
        image = upstream.pad_to_multiples_of(image, multiple=8, mode="reflect")
        coarse = model(image).clamp(0, 1)
        rgb = coarse[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
        # Exact official Stage I conversion, including NumPy's rint rounding.
        save_png_atomic(Image.fromarray(numpy.rint(rgb * 255).astype(numpy.uint8)), output)
    return finish_measurement(torch, device, measurement)


def compute_diffusion(pair, coarse_path, output, steps, pipeline, upstream,
                      args, torch, Image, to_tensor, save_image, device):
    measurement = start_measurement(torch, device)
    with torch.inference_mode():
        with Image.open(pair["input"]) as source:
            image = to_tensor(source.convert("RGB")).unsqueeze(0).to(device)
        with Image.open(coarse_path) as source:
            coarse = to_tensor(source.convert("RGB")).unsqueeze(0).to(device)
        image = upstream.pad_to_multiples_of(image, multiple=8)
        coarse = upstream.pad_to_multiples_of(coarse, multiple=8)
        upstream.seed_everything(args.seed)
        from contextlib import nullcontext
        schedule = nullcontext()
        if steps == 1:
            from utils.sampler import SpacedSampler
            from .one_step import single_step_schedule
            schedule = single_step_schedule(SpacedSampler, repo=args.repo,
                                            parameterization=pipeline.diffusion.parameterization)
        with schedule:
            restored = pipeline.run(lq=image, stage1=coarse, steps=steps, tiled=True,
                                    tile_size=args.tile_size, tile_stride=args.tile_stride,
                                    fidelity_input=image)
        width, height = pair["size"]
        restored = restored[:, :, :height, :width]
        temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
        # Preserve torchvision's official final-image rounding and clipping.
        save_image((restored + 1) / 2, temporary, format="PNG")
        os.replace(temporary, output)
    return finish_measurement(torch, device, measurement)


def read_stage1_timings(path):
    result = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(RUNTIME_FIELDS):
                raise ValueError(f"Unexpected runtime CSV schema: {path}")
            for row in reader:
                if row["method"] == "stage1":
                    result[row["id"]] = {
                        key: float(row[key]) if row[key] else None
                        for key in ("elapsed_seconds", "peak_allocated_mib")
                    }
    return result


def record_runtime(path, run_id, pair, method, steps, seed, output, timing, stage1_timing):
    first = not path.exists() or path.stat().st_size == 0
    stage1_seconds = stage1_timing.get("elapsed_seconds") if stage1_timing else None
    own_seconds = timing["elapsed_seconds"]
    is_stage1 = method == "stage1"
    peaks = [value for value in (timing["peak_allocated_mib"],
             stage1_timing.get("peak_allocated_mib") if stage1_timing else None) if value is not None]
    row = dict(timing, run_id=run_id, split=pair["split"], id=pair["id"], method=method,
               steps=steps, seed=seed, width=pair["size"][0], height=pair["size"][1],
               stage1_seconds=own_seconds if is_stage1 else stage1_seconds,
               stage2_seconds=0.0 if is_stage1 else own_seconds,
               total_seconds=own_seconds if is_stage1 else (
                   own_seconds + stage1_seconds if stage1_seconds is not None else None),
               combined_peak_allocated_mib=max(peaks) if peaks else None, output=str(output))
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUNTIME_FIELDS)
        if first:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("ATTN_MODE", "sdp")
    import numpy
    import torch
    from PIL import Image
    from torchvision.transforms import ToTensor
    from torchvision.utils import save_image

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs, dataset_identity = read_manifest(args.manifest, Image)
    diffusion_pairs = [] if args.stage1_only else [pair for pair in pairs if pair["split"] == "val" or args.cache_train_diffusion]
    for pair in diffusion_pairs:
        width, height = pair["size"]
        if min((width + 7) // 8 * 8, (height + 7) // 8 * 8) < args.tile_size:
            raise ValueError(f"{pair['id']} is smaller than --tile-size {args.tile_size}; use a smaller tile")
    run_id = ensure_metadata(args, dataset_identity, torch, numpy)
    stage1_dir = args.cache_root / "stage1"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = args.cache_root / "per_image_runtime.csv"
    stage1_timings = read_stage1_timings(runtime_path)
    pending_stage1 = [pair for pair in pairs if not (
        args.resume and valid_png(stage1_dir / f"{pair['id']}.png", pair["size"], Image))]
    pending_diffusion = {}
    for steps in args.steps:
        folder = args.cache_root / f"diffur3_{steps}"
        folder.mkdir(parents=True, exist_ok=True)
        pending_diffusion[steps] = [pair for pair in diffusion_pairs if not (
            args.resume and valid_png(folder / f"{pair['id']}_output.png", pair["size"], Image))]
    print(f"Pending: Stage I {len(pending_stage1)}/{len(pairs)}; " + "; ".join(
        f"DiffUR3-{steps} {len(work)}/{len(diffusion_pairs)}" for steps, work in pending_diffusion.items()),
        flush=True)
    if not pending_stage1 and not any(pending_diffusion.values()):
        print("All requested cached PNGs passed provenance and image verification.", flush=True)
        return

    original_cwd = Path.cwd()
    os.chdir(args.repo)
    try:
        upstream = load_upstream(args.repo)
        cfg = upstream.OmegaConf.load(args.repo / "configs" / "inference.yaml")
        device = torch.device(args.device)
        to_tensor = ToTensor()
        upstream.seed_everything(args.seed)
        if pending_stage1:
            model = load_stage1(upstream, cfg, args.checkpoints, device)
            for index, pair in enumerate(pending_stage1, 1):
                output = stage1_dir / f"{pair['id']}.png"
                timing = compute_stage1(pair, output, model, upstream, torch, numpy, Image, to_tensor, device)
                record_runtime(runtime_path, run_id, pair, "stage1", 0, args.seed, output, timing, None)
                stage1_timings[pair["id"]] = timing
                print(f"Stage I [{index}/{len(pending_stage1)}] {pair['id']}: "
                      f"{timing['elapsed_seconds']:.3f}s", flush=True)
            model.to("cpu")
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if any(pending_diffusion.values()):
            pipeline = load_diffusion(upstream, cfg, args.checkpoints, device)
            for steps, work in pending_diffusion.items():
                for index, pair in enumerate(work, 1):
                    output = args.cache_root / f"diffur3_{steps}" / f"{pair['id']}_output.png"
                    timing = compute_diffusion(
                        pair, stage1_dir / f"{pair['id']}.png", output, steps, pipeline,
                        upstream, args, torch, Image, to_tensor, save_image, device)
                    record_runtime(runtime_path, run_id, pair, f"diffur3_{steps}", steps, args.seed,
                                   output, timing, stage1_timings.get(pair["id"]))
                    print(f"DiffUR3-{steps} [{index}/{len(work)}] {pair['id']}: "
                          f"{timing['elapsed_seconds']:.3f}s", flush=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
    finally:
        os.chdir(original_cwd)
    print(f"Caches and synchronized per-image runtimes saved to {args.cache_root}", flush=True)


if __name__ == "__main__":
    main()
