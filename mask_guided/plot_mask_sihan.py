"""Make the mask-guided comparison figures from the completed, locked experiment.

Run with the project's diffur3 Python after the official per_image.csv is ready.
All figure generation and verification use the CPU.
The original mask gallery ranks Y-PSNR and uses centered windows. This figure
uses Sihan's ranked_crops protocol for image ranks and GT texture windows.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MASK = ROOT / "output" / "mask_guided"
COMPARISON = MASK / "sihan_comparison"
sys.path.insert(0, str(ROOT / "partner_handoff" / "cs302_complete_study"))
from drift_experiment.study_score import LUMA, _sobel, delta_summary, read_rgb


INK, MUTED = "#162C3B", "#405768"
RULE, PAPER = "#CCD6D9", "#FFFFFF"
TEAL, CORAL, NEUTRAL = "#006D70", "#AA392F", "#536675"
LABELS = ("Wet input", "Stage I", "E2  DiffUR3", "E3  Mask-guided", "Reliability mask", "Clean reference")
PATH_FIELDS = ("wet_path", "stage1_path", "e2_path", "e3_path", "mask_path", "gt_path")


def font(size, bold=False):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, xy, message, size, fill=INK, bold=False, anchor="lt"):
    draw.text(xy, message, font=font(size, bold), fill=fill, anchor=anchor)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def rank_images(rows, expected):
    scores = {"E2": {}, "E3": {}}
    for row in rows:
        method, image = row["method"], row["image"]
        if method not in scores:
            continue
        if row["replicate"] != "D231" or row["scene"] != image.split("-")[0]:
            raise ValueError(f"Unexpected replicate or scene in {method}/{image}")
        score = float(row["sobel_luma_l1"])
        if not math.isfinite(score) or score < 0 or image in scores[method]:
            raise ValueError(f"Invalid or repeated Sobel observation for {method}/{image}")
        scores[method][image] = score
    if set(scores["E2"]) != expected or set(scores["E3"]) != expected:
        raise ValueError("The scored E2/E3 images differ from the official test manifest")

    # Sihan's ranked_crops uses tuple order (gain, image), including tie breaks.
    ranking = sorted((scores["E2"][i] - scores["E3"][i], i) for i in expected)
    return [
        dict(rank_ascending=rank, image=image, scene=image.split("-")[0],
             e2_sobel=scores["E2"][image], e3_sobel=scores["E3"][image], average_sobel_gain=gain)
        for rank, (gain, image) in enumerate(ranking, start=1)
    ]


def textured_crop(gt):
    side = min(256, *gt.shape[:2])
    gx, gy = _sobel(gt @ LUMA)
    energy = np.pad(np.abs(gx) + np.abs(gy), 1, mode="edge")

    def starts(length):
        grid = range(0, length - side + 1, max(1, side // 2))
        return sorted(set(grid) | {length - side})

    magnitude, top, left = max(
        (energy[y:y + side, x:x + side].mean(), y, x)
        for y in starts(gt.shape[0]) for x in starts(gt.shape[1])
    )
    return left, top, side, float(magnitude)


def official_paths(image):
    data = ROOT / "RDRF" / "RDRF-testing"
    baseline = ROOT / "output" / "diffur3_rdrf"
    source, restored = image + ".png", image + "_output.png"
    return (
        data / "LQ" / source, baseline / "stage1" / source, baseline / restored,
        MASK / "test" / restored, MASK / "test" / "masks" / source,
        data / "GT" / (image.split("-")[0] + ".png"),
    )


def case_figure(ranking, paths_for, destination, dataset_label):
    tile, gap, x0, y0, row_pitch = 256, 12, 234, 165, 277
    width = x0 + 6 * (tile + gap) - gap + 35
    canvas = Image.new("RGB", (width, 1120), PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, (36, 26), "Where mask guidance changes edge recovery", 42, bold=True)
    label(draw, (37, 89), dataset_label, 23, MUTED)
    for col, title in enumerate(LABELS):
        label(draw, (x0 + col * (tile + gap), y0 - 38), title, 24, bold=True)

    cases = []
    positions = (("gain", -1, "Largest gain"), ("median", len(ranking) // 2, "Median gain"), ("loss", 0, "Smallest gain"))
    for row_num, (selection, index, title) in enumerate(positions):
        record = ranking[index]
        paths = paths_for(record["image"])
        images = [read_rgb(path) for path in paths]
        gt = images[-1]
        if any(im.shape != gt.shape for im in images):
            raise ValueError(f"Image geometry differs for {record['image']}")
        gt_luma = gt @ LUMA
        for pixels, key in zip(images[2:4], ("e2_sobel", "e3_sobel")):
            dx, dy = _sobel(pixels @ LUMA - gt_luma)
            measured = (np.abs(dx).mean() + np.abs(dy).mean()) / 2
            if not math.isclose(measured, record[key], rel_tol=1e-7, abs_tol=1e-10):
                raise ValueError(f"Scored {key} disagrees with PNG for {record['image']}")
        x, y, side, magnitude = textured_crop(gt)
        case = dict(selection=selection, **record, display_replicate="D231",
                    left=x, top=y, side=side, gt_mean_sobel_energy=magnitude)
        case.update((key, path.relative_to(ROOT).as_posix()) for key, path in zip(PATH_FIELDS, paths))
        cases.append(case)

        row_y = y0 + row_pitch * row_num
        gain = record["average_sobel_gain"]
        label(draw, (36, row_y + 27), title, 26, bold=True)
        label(draw, (36, row_y + 77), record["image"], 27)
        label(draw, (36, row_y + 124), f"{1000 * gain:+.3f}", 33, TEAL if gain >= 0 else CORAL, bold=True)
        label(draw, (36, row_y + 168), "Sobel gain × 1,000", 18, MUTED)
        for col, pixels in enumerate(images):
            crop = Image.fromarray(pixels[y:y + side, x:x + side])
            if side != tile:
                crop = crop.resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(crop, (x0 + col * (tile + gap), row_y))

    draw.line((36, 994, width - 36, 994), fill=RULE, width=2)
    label(draw, (36, 1010), "Whole-image Sobel gain = E2 error − E3 error. Positive values favor E3. White mask pixels indicate greater trust in the wet input.", 21, MUTED)
    label(draw, (36, 1044), "All six panels use the same 256 × 256 window, selected by maximum Sobel texture energy in the clean reference.", 21, MUTED)
    label(draw, (36, 1078), "These cases follow Sihan's ranking and crop rule. The original mask experiment gallery uses Y-PSNR ranks and centered crops.", 21, MUTED)
    canvas.save(destination, dpi=(160, 160))
    return cases


def validation_figure(rows, selection, destination, dataset_label):
    base = selection["baseline"]
    chosen = selection["selected"]
    candidates = {(row["method"], row["lambda"]): row for row in rows if row["method"] != "baseline"}
    keys = [(method, strength) for method in ("cross", "filter") for strength in (0.5, 1.0, 2.0)]
    if len(rows) != 7 or set(candidates) != set(keys) or any(row["images"] != 24 for row in rows):
        raise ValueError("Validation plot requires all seven completed 24-image groups")
    metrics = [
        ("Δ Y-PSNR (dB)", "Higher is better", [candidates[key]["psnr"] - base["psnr"] for key in keys], -0.05, 3),
        ("Δ LPIPS-Alex", "Lower is better", [candidates[key]["lpips"] - base["lpips"] for key in keys], 0.002, 4),
        ("Preservation error ratio", "Lower is better", [candidates[key]["preservation_ratio"] for key in keys], 1.0, 3),
    ]
    canvas = Image.new("RGB", (1640, 785), PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, (36, 28), "Which mask and strength pass validation?", 41, bold=True)
    label(draw, (37, 89), dataset_label, 22, MUTED)
    y0, row_pitch = 214, 68
    label(draw, (36, 145), "Mask / strength", 24, bold=True)
    label(draw, (1453, 145), "Fidelity gates", 23, bold=True)
    for index, key in enumerate(keys):
        method, strength = key
        row = candidates[key]
        center = y0 + index * row_pitch + 11
        if index % 2 == 0:
            draw.rectangle((24, center - 30, 1616, center + 30), fill="#F3F6F6")
        selected = (method, strength) == (chosen["method"], chosen["lambda"])
        if selected:
            draw.rectangle((24, center - 30, 30, center + 30), fill=TEAL)
        label(draw, (39, center), f"{method.title()}   λ {strength:g}", 24, bold=selected, anchor="lm")
        passed = row["passes_fidelity_constraints"]
        label(draw, (1453, center), "Pass" if passed else "Fail", 24, TEAL if passed else CORAL, bold=True, anchor="lm")

    for i, (title, direction, values, gate, precision) in enumerate(metrics):
        start = 239 + 402 * i
        width = 245
        ref = 1.0 if i == 2 else 0.0
        low, high = min(*values, ref, gate), max(*values, ref, gate)
        pad = max((high - low) * 0.07, 0.00001)
        low, high = low - pad, high + pad

        def xp(value):
            return round(start + width * (value - low) / (high - low))

        label(draw, (start, 145), title, 24, bold=True)
        label(draw, (start, 179), direction, 18, MUTED)
        top, bottom = y0 - 11, y0 + 5 * row_pitch + 40
        draw.line((xp(ref), top, xp(ref), bottom), fill=NEUTRAL, width=2)
        if i < 2:
            for y in range(top, bottom, 10):
                draw.line((xp(gate), y, xp(gate), min(y + 4, bottom)), fill=CORAL, width=2)
        for index, value in enumerate(values):
            good = value >= gate if i == 0 else value <= gate
            col = TEAL if good else CORAL
            center = y0 + index * row_pitch + 11
            draw.line((xp(ref), center, xp(value), center), fill=col, width=2)
            draw.ellipse((xp(value) - 6, center - 6, xp(value) + 6, center + 6), fill=col)
            number = f"{value:.{precision}f}" if i == 2 else f"{value:+.{precision}f}"
            label(draw, (start + width + 18, center), number, 22, anchor="lm")

    draw.line((36, 612, 1604, 612), fill=RULE, width=2)
    label(draw, (36, 633), "Fidelity gates allow a Y-PSNR drop of 0.05 dB and an LPIPS increase of 0.002. Solid lines show E2 and dashed lines mark the gates.", 21, MUTED)
    label(draw, (36, 671), "The preservation ratio averages reliable-region RGB and signed Sobel error, each relative to E2. A value below 1 favors E3.", 21, MUTED)
    choice = f"The positive-strength test uses {chosen['method']} at λ {chosen['lambda']:g}.     Allowing abstention selects λ {selection['best_including_abstention_lambda']:g}."
    label(draw, (36, 732), choice, 25, TEAL, bold=True)
    canvas.save(destination, dpi=(160, 160))


EFFECT_METRICS = (
    ("y_psnr", "Y-PSNR (dB)", 1, True),
    ("reliable_gt_mae", "Reliable-region RGB MAE × 1,000", 1000, False),
    ("reliable_sobel_mae", "Reliable-region Sobel MAE × 1,000", 1000, False),
    ("sift_coverage_pct", "SIFT coverage (percentage points)", 1, True),
)


def scene_effects(scene_rows, contrast_rows, scene_counts):
    arms = {"E2": {}, "E3": {}}
    for row in scene_rows:
        method, scene = row["method"], row["scene"]
        if method in arms:
            if scene in arms[method] or int(row["replicates"]) != 1 or int(row["images"]) != scene_counts.get(scene):
                raise ValueError(f"Unexpected per-scene row for {method}/{scene}")
            arms[method][scene] = row
    if any(set(panel) != set(scene_counts) for panel in arms.values()):
        raise ValueError("Scene rows differ from the E2/E3 official panel")
    effects = []
    for key, title, scale, higher in EFFECT_METRICS:
        matching = [r for r in contrast_rows if (r["method"], r["reference"], r["metric"]) == ("E3", "E2", key)]
        if len(matching) != 1:
            raise ValueError(f"Expected one E3−E2 paired contrast for {key}")
        contrast = matching[0]
        deltas = []
        for scene in sorted(scene_counts):
            e2, e3 = arms["E2"][scene][key], arms["E3"][scene][key]
            if e2 not in (None, "") and e3 not in (None, ""):
                deltas.append(float(e3) - float(e2))
        if len(deltas) < 2 or not np.isfinite(deltas).all():
            raise ValueError(f"At least two finite paired scenes are needed for {key}")
        values = np.asarray(deltas)
        # Use the same scene order and resampling kernel as the formal scorer.
        check = delta_summary(values, key, draws=10000, seed=302)
        favorable = int(np.sum(values > 0 if higher else values < 0))
        if int(contrast["paired_scenes"]) != len(values) or int(contrast["improved_scenes"]) != favorable:
            raise ValueError(f"{key} scene counts disagree with paired_contrasts.csv")
        for field in ("mean_delta", "ci_low", "ci_high"):
            if not math.isclose(check[field], float(contrast[field]), rel_tol=1e-8, abs_tol=1e-11):
                raise ValueError(f"{key} {field} differs from paired_contrasts.csv")
        interval = [scale * float(contrast[k]) for k in ("ci_low", "mean_delta", "ci_high")]
        effects.append((title, higher, values * scale, favorable, interval))
    return effects


def effect_panel(draw, origin, effect):
    x, y = origin
    title, higher, values, favorable, (lo, mean, hi) = effect
    label(draw, (x, y), title, 30, bold=True)
    direction = "Positive" if higher else "Negative"
    label(draw, (x, y + 48), f"{direction} differences favor E3  ·  {favorable} of {len(values)} scenes improved", 21, MUTED)
    left, right = x + 46, x + 746
    top, bottom = y + 108, y + 246
    low, high = min(0, values.min()), max(0, values.max())
    raw_step = (high - low) / 5 or 0.1
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = min(s * magnitude for s in (1, 2, 2.5, 5, 10) if s * magnitude >= raw_step - raw_step * 1e-12)
    first, last = math.floor(low / step), math.ceil(high / step)
    if first == last:
        first, last = -1, 1
    tick_values = np.arange(first, last + 1) * step
    lo_axis, hi_axis = tick_values[0], tick_values[-1]
    def xp(value):
        return round(left + (right - left) * (value - lo_axis) / (hi_axis - lo_axis))

    bins = np.linspace(lo_axis, hi_axis, 5 * (last - first) + 1)
    counts, _ = np.histogram(values, bins)
    if counts.sum() != len(values):
        raise ValueError(f"Histogram omitted scene values in {title}")
    max_count = max(2, int(counts.max()))
    for count in (0, max_count):
        h = bottom - round((bottom - top) * count / max_count)
        draw.line((left, h, right, h), fill=RULE)
        label(draw, (left - 8, h), str(count), 16, MUTED, anchor="rm")
    label(draw, (left - 28, top - 23), "Scenes", 17, MUTED)
    for i, count in enumerate(counts):
        if count:
            h = bottom - round((bottom - top) * count / max_count)
            draw.rectangle((xp(bins[i]) + 1, h, xp(bins[i + 1]) - 1, bottom - 1), fill="#8DA8B5")
    for tick in tick_values:
        pos = xp(tick)
        draw.line((pos, bottom, pos, bottom + 5), fill=NEUTRAL)
        label(draw, (pos, bottom + 10), f"{tick:.3g}", 18, MUTED, anchor="mt")
    for h in range(top, bottom + 1, 9):
        draw.line((xp(0), h, xp(0), min(h + 4, bottom)), fill=INK, width=2)

    yy = bottom + 51
    draw.line((left, yy, right, yy), fill=RULE)
    draw.line((xp(0), yy - 7, xp(0), yy + 7), fill=INK, width=2)
    draw.line((xp(lo), yy, xp(hi), yy), fill=TEAL, width=5)
    for endpoint in (lo, hi):
        draw.line((xp(endpoint), yy - 7, xp(endpoint), yy + 7), fill=TEAL, width=3)
    mx = xp(mean)
    draw.polygon([(mx, yy - 8), (mx + 8, yy), (mx, yy + 8), (mx - 8, yy)], fill=TEAL)
    label(draw, (x, y + 324), f"Mean {mean:+.3f}     95% CI [{lo:+.3f}, {hi:+.3f}]", 24, TEAL, bold=True)


def official_scene_figure(effects, destination, dataset_label):
    canvas = Image.new("RGB", (1680, 1020), PAPER)
    draw = ImageDraw.Draw(canvas)
    label(draw, (36, 27), "How mask guidance changes each test scene", 42, bold=True)
    label(draw, (37, 89), dataset_label, 24, MUTED)
    for index, effect in enumerate(effects):
        effect_panel(draw, (38 + (index % 2) * 825, 160 + (index // 2) * 390), effect)
    draw.line((36, 931, 1644, 931), fill=RULE, width=2)
    label(draw, (36, 947), "Bars count scene-level differences (E3 − E2). The dashed line marks zero. Diamonds show the equal-weight scene mean.", 20, MUTED)
    label(draw, (36, 982), "Intervals use 10,000 paired scene bootstrap draws, conditional on diffusion seed 231. Scenes with ties are included in the denominator.", 20, MUTED)
    canvas.save(destination, dpi=(160, 160))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=COMPARISON / "per_image.csv", help="Official comparison per-image table")
    parser.add_argument("--out", type=Path, default=COMPARISON / "figures")
    args = parser.parse_args()
    expected = {Path(name).stem for name in load_json(MASK / "protocol.json")["test_images"]}
    if len(expected) != 277 or len({image.split("-")[0] for image in expected}) != 91:
        raise ValueError("Official RDRF panel requires 277 images from 91 scenes")
    ranking = rank_images(read_table(args.csv), expected)
    effects = scene_effects(read_table(args.csv.with_name("per_scene.csv")),
                            read_table(args.csv.with_name("paired_contrasts.csv")),
                            Counter(image.split("-")[0] for image in expected))
    validation = load_json(MASK / "validation_metrics.json")
    selection = load_json(MASK / "selection.json")
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as staging:
        folder = Path(staging)
        cases = case_figure(ranking, official_paths, folder / "qualitative_cases.png",
                            "RDRF official test  ·  277 images from 91 scenes  ·  single diffusion seed 231")
        write_table(folder / "case_index.csv", cases)
        write_table(folder / "sobel_ranking.csv", ranking)
        validation_figure(validation, selection, folder / "validation_ablation.png",
                          "RDRF held-out validation  ·  24 images from 24 scenes  ·  six positive-strength settings compared with E2")
        official_scene_figure(effects, folder / "official_scene_effects.png",
                              "RDRF official test  ·  277 paired images from 91 scenes  ·  mask-guided E3 minus original DiffUR3 E2")
        for item in sorted(folder.iterdir()):
            target = args.out / item.name
            item.replace(target)
            print(target)


if __name__ == "__main__":
    main()
