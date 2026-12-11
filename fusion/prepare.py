"""Rebuild the archived scene split against a local copy of RDRF."""
import argparse
import csv
import json
from pathlib import Path


def prepare(root, split, out):
    root = Path(root).resolve()
    name = 'RDRF-training' if split == 'development' else 'RDRF-testing'
    if root.name != name:
        root = root / name
    if not root.is_dir():
        raise FileNotFoundError(f"Expected {root} with LQ and GT directories")
    def directory(choices):
        found = [p for p in root.iterdir() if p.is_dir() and p.name.casefold() in choices]
        if len(found) != 1:
            raise ValueError(f"Expected one of {sorted(choices)} under {root}")
        return found[0]
    wet, gt = directory({'lq', 'input'}), directory({'gt'})
    manifest = dict(split_kind=split, data_root=str(root), train_pairs=[], val_pairs=[])
    with (Path(__file__).parent / 'splits' / (split + '.csv')).open() as stream:
        for row in csv.DictReader(stream):
            source, target = wet / row['input'], gt / row['gt']
            for p in (source, target):
                if not p.is_file():
                    raise FileNotFoundError(p)
            name = row['id']
            manifest[row['partition'] + '_pairs'].append(dict(
                id=name, scene=name.split('-')[0], input=str(source), gt=str(target)))
    out = Path(out)
    if out.exists() and json.loads(out.read_text(encoding='utf8')) != manifest:
        raise ValueError(f"Different manifest already exists at {out}; use another output path")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(f"{out}: {len(manifest['train_pairs'])} training, {len(manifest['val_pairs'])} evaluation images")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Parent of RDRF-training and RDRF-testing')
    parser.add_argument('--split', choices=['development','official_test'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(args.data, args.split, args.out)
