"""Render the presentation's validation mask and official test failure example."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fusion.evaluate import LUMA, _sobel
from fusion.images import read_rgb


def texture_window(gt):
    side = min(256, *gt.shape[:2])
    dx, dy = _sobel(gt @ LUMA)
    energy = np.pad(np.abs(dx) + np.abs(dy), 1, mode="edge")
    def starts(length):
        return sorted(set(range(0, length - side + 1, max(1, side // 2))) | {length - side})
    _, y, x = max((energy[y:y+side, x:x+side].mean(), y, x)
                  for y in starts(gt.shape[0]) for x in starts(gt.shape[1]))
    return x, y, side


def edge_error(rgb, gt):
    if rgb.shape != gt.shape or min(gt.shape[:2]) < 3:
        raise ValueError("Expected aligned RGB predictions and references at least 3 pixels wide")
    dx, dy = _sobel(rgb @ LUMA - gt @ LUMA)
    return float((np.abs(dx).mean() + np.abs(dy).mean()) / 2)


def image_dir(split, names):
    choices = [p for p in split.iterdir() if p.name.lower() in names and p.is_dir()]
    if len(choices) != 1:
        raise ValueError(f"Expected one of {names} under {split}")
    return choices[0]


def strip(images, labels, title, path):
    if len({im.size for im in images}) != 1:
        raise ValueError("The panels have different dimensions")
    images = [im.copy() for im in images]
    for image in images:
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    w, h = images[0].size
    font = ImageFont.load_default(size=18)
    canvas = Image.new("RGB", (16 + len(images)*(w+8) + 8, h+80), "#f7f9f9")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 8), title, font=font, fill="#162e39")
    for i, (im, label) in enumerate(zip(images, labels)):
        x = 16 + i*(w+8)
        canvas.paste(im, (x, 40))
        draw.text((x, h+45), label, font=font, fill="#162e39")
    canvas.save(path)


def validation_mask(data, experiment, out):
    name = "008-029.png"
    wet = image_dir(data / "RDRF-training", ("lq", "input")) / name
    mask = experiment / "validation/filter_0.5/masks" / name
    with Image.open(wet) as x, Image.open(mask) as m:
        strip([x.convert("RGB"), m.convert("RGB")], ["Wet input", "Filtering reliability map"],
              "RDRF validation  /  008-029", out / "validation-mask.png")


def failure_crop(data, baseline, experiment, names, out):
    gt_dir = image_dir(data / "RDRF-testing", ("gt",))
    def paths(name):
        filename = name + "_output.png"
        return baseline / filename, experiment / "test" / filename, gt_dir / (name.split("-")[0]+".png")
    worst = None
    for file in names:
        name = Path(file).stem
        original, guided, clean = map(read_rgb, paths(name))
        e2, e3 = edge_error(original, clean), edge_error(guided, clean)
        row = (e2-e3, name, e2, e3)
        if worst is None or row < worst:
            worst = row
    if worst is None:
        raise ValueError("No images to rank")
    gain, case, e2, e3 = worst
    original, guided, clean = map(read_rgb, paths(case))
    x, y, size = texture_window(clean)
    imgs = [Image.fromarray(a[y:y+size, x:x+size]) for a in (original, guided, clean)]
    strip(imgs, ["Original gate", "Mask-guided gate", "Clean reference"],
          "RDRF official test  /  " + case, out / "gate-failure.png")
    info = dict(image=case, selection="minimum E2 minus E3 whole-image Sobel error",
                original_sobel=e2, guided_sobel=e3, gain=gain, left=x, top=y, side=size)
    (out / "gate-failure.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["mask", "failure", "both"], default="both")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/gate-baseline"))
    parser.add_argument("--experiment", type=Path, default=Path("runs/gate"))
    parser.add_argument("--out", type=Path, default=Path("runs/gate/figures"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figure in ("mask", "both"):
        validation_mask(args.data, args.experiment, args.out)
        print(args.out / "validation-mask.png")
    if args.figure in ("failure", "both"):
        plan = json.loads((args.experiment / "protocol.json").read_text(encoding="utf-8"))
        names = plan["test_images"]
        if ((plan["diffusion_seed"], plan["steps"]) != (231, 50) or len(set(names)) != 277
                or len(names) != 277 or len({n.split("-")[0] for n in names}) != 91):
            raise ValueError("Expected the 277-image official panel at seed 231 and 50 diffusion steps")
        info = failure_crop(args.data, args.baseline, args.experiment, names, args.out)
        print(args.out / "gate-failure.png", info)


if __name__ == "__main__":
    main()
