"""Fetch released DiffUR3 weights and RDRF pairs for the full experiments."""
import argparse
from pathlib import Path
import shutil
import zipfile


WEIGHTS = {
    "stage1.pth": "1B5syGB0FvYLM7xudVZNu2uFLqE1H0p9M",
    "stage2.pt": "16RGTiElX0kzBibbI7jc4BreK5SIeFvUc",
    "fidelity_encoder.pt": "14wruLsHlT9HzOuFVxcqFGxWBrecQRC-B",
    "v2-1_512-ema-pruned.ckpt": "1IFFqrIoRVVtSE9UxWDeMB2rfOa2ox-4h",
}
DATA = {
    "training": "13r7TljW3kAYsEOBAIGsgX00SXJ5gDRBX",
    "testing": "1U_uVRfSjdOQMyPfeNQV_GOPfNCWBinrv",
}


def fetch(file_id, destination):
    if destination.is_file() and destination.stat().st_size:
        print(f"Reusing {destination}")
        return
    import gdown
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    result = gdown.download(id=file_id, output=str(partial), resume=True)
    if not result or not partial.is_file() or not partial.stat().st_size:
        raise RuntimeError(f"Download failed. Put the official file at {destination} and retry.")
    with partial.open("rb") as file:
        if b"<html" in file.read(512).lower():
            raise ValueError(f"Received HTML for {destination.name}. Use the manual download.")
    partial.replace(destination)


def unpack_pairs(archive, destination):
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. To use it, skip this download.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, zipfile.ZipFile(archive) as source:
        root = Path(tmp)
        for member in source.infolist():
            path = (root / member.filename).resolve()
            if not path.is_relative_to(root.resolve()) or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe ZIP entry {member.filename}")
            if member.is_dir():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        candidates = []
        for path in [root, *root.rglob("*")]:
            if not path.is_dir() or "__MACOSX" in path.parts:
                continue
            children = {p.name.lower() for p in path.iterdir() if p.is_dir()}
            if "gt" in children and children & {"lq", "input"}:
                candidates.append(path)
        if len(candidates) != 1:
            raise ValueError(f"Expected one input/GT directory pair inside {archive}.")
        candidates[0].rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Download all four released weights.")
    parser.add_argument("--data", choices=tuple(DATA), nargs="+", help="Download and unpack selected RDRF splits.")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    if not args.weights and not args.data:
        parser.error("Select --weights and/or --data training testing.")
    if args.weights:
        for key, value in WEIGHTS.items():
            fetch(value, args.weights_dir / key)
    for split in dict.fromkeys(args.data or []):
        target = args.data_dir / f"RDRF-{split}"
        if target.is_dir():
            folders = {p.name.lower() for p in target.iterdir() if p.is_dir()}
            if "gt" in folders and folders & {"lq", "input"}:
                print(f"Reusing {target}")
                continue
            raise FileExistsError(f"Expected input/ and gt/ inside existing {target}.")
        archive = args.data_dir / "downloads" / f"{target.name}.zip"
        fetch(DATA[split], archive)
        unpack_pairs(archive, target)
        print(f"Prepared {target}")


if __name__ == "__main__":
    main()
