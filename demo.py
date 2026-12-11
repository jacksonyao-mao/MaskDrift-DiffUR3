"""Try fixed fusion on a small RDRF crop with cached baseline predictions."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fusion.blend import fixed_blend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "examples" / "057-001"

    def read(name):
        with Image.open(source / f"{name}.png") as image:
            return np.array(image.convert("RGB"))

    wet, stage, diffusion, truth = map(read, ("wet", "stage1", "diffur3_50", "gt"))
    fused = fixed_blend(stage, diffusion)
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(fused).save(args.out / "fixed.png")
    panels = [("Wet photo", wet), ("Stage I", stage), ("DiffUR3 / 50", diffusion),
              ("Fixed fusion / 50", fused), ("Clean reference", truth)]
    h, w = truth.shape[:2]
    sheet = Image.new("RGB", (len(panels) * w, h + 28), "#182627")
    draw = ImageDraw.Draw(sheet)
    for i, (label, pixels) in enumerate(panels):
        x = i * w
        draw.text((x + 8, 7), label, fill="white")
        sheet.paste(Image.fromarray(pixels), (x, 28))
        if label != "Clean reference":
            mae = np.abs(pixels.astype(float) - truth).mean()
            print(f"{label:<19} RGB mean absolute error {mae:.3f} / 255")
    target = args.out / "comparison.png"
    sheet.save(target)
    print(f"Wrote {target.resolve()}")


if __name__ == "__main__":
    main()
