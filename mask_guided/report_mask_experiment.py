"""Render the completed mask-guided experiment as a report and image gallery."""

import csv
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
from struct import unpack
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "mask_guided"
BASELINE = ROOT / "output" / "diffur3_rdrf"
DATA = ROOT / "RDRF" / "RDRF-testing"
METHODS = {"baseline": "原版 E2", "cross": "Cross-estimate", "filter": "Filtering"}
METRICS = (
    ("psnr", "全图 Y-PSNR ↑（dB）", 3),
    ("ssim", "全图 Y-SSIM ↑", 5),
    ("lpips", "全图 LPIPS-Alex ↓", 5),
    ("rgb_psnr", "全图 RGB-PSNR ↑（dB）", 3),
    ("rgb_mae", "全图 RGB MAE ↓", 6),
    ("sobel_mae", "全图有符号 Sobel MAE ↓", 6),
    ("reliable_gt_mae", "可靠区 RGB GT MAE ↓", 6),
    ("reliable_sobel_mae", "可靠区有符号 Sobel MAE ↓", 6),
    ("reliable_input_change", "可靠区输出相对湿图的 RGB MAE", 6),
    ("corrupted_psnr", "退化区 RGB-PSNR ↑（dB）", 3),
    ("reliable_coverage", "可靠区像素比例", 5),
    ("corrupted_coverage", "退化区像素比例", 5),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, digits, signed=False):
    if value is None:
        return "—"
    require(math.isfinite(value), "报告中有非有限数值")
    return format(value, f"{'+' if signed else ''}.{digits}f")


def result_paths(name):
    stem = Path(name).stem
    scene = stem.split("-")[0]
    restored = stem + "_output.png"
    return (
        ("湿图 X", DATA / "LQ" / name),
        ("Stage I A", BASELINE / "stage1" / name),
        ("原版 E2", BASELINE / restored),
        ("引导版 E3", OUT / "test" / restored),
        ("可靠性掩码 M", OUT / "test" / "masks" / name),
        ("干净参考 GT", DATA / "GT" / (scene + ".png")),
    )


def complete_inputs():
    files = (
        "status", "protocol", "manifest", "scales", "zero_check",
        "validation_metrics", "selection", "benchmark", "test_metrics",
    )
    missing = [name for name in files if not (OUT / f"{name}.json").is_file()]
    require(not missing, "实验尚未完成，缺少 " + ", ".join(f"{name}.json" for name in missing))
    bundle = {name: read_json(OUT / f"{name}.json") for name in files}
    require(bundle["status"]["phase"] == "complete", "实验尚未进入 complete 状态")
    plan, manifest = bundle["protocol"], bundle["manifest"]
    digest = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    require(manifest["protocol_sha256"] == digest, "实验协议 SHA-256 不匹配")
    require(
        manifest["sources"] and all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in manifest["sources"].values()),
        "缺少有效的实验源文件 SHA-256",
    )
    calibration, validation = plan["calibration_images"], plan["validation_images"]
    calibration_scenes = {name.split("-")[0] for name in calibration}
    validation_scenes = {name.split("-")[0] for name in validation}
    require(
        len(calibration) == len(calibration_scenes) == 192
        and calibration_scenes == set(plan["train_scenes"])
        and len(validation) == len(validation_scenes) == 24
        and validation_scenes == set(plan["validation_scenes"])
        and not calibration_scenes & validation_scenes,
        "校准与验证场景划分不完整或有重叠",
    )
    chosen = bundle["selection"]["selected"]
    choices = bundle["validation_metrics"]
    actual = {(row["method"], row["lambda"]) for row in choices if row["images"] == 24}
    expected = {("baseline", 0)} | {
        (method, strength) for method in plan["mask_methods"] for strength in plan["strengths"]
    }
    require(len(choices) == len(expected) == 7 and actual == expected, "验证结果未覆盖 7 个配置与每组 24 张图")
    require(chosen in choices and chosen["lambda"] > 0, "测试配置不在已完成的正 λ 验证结果中")
    require(bundle["selection"]["selection_used_only_validation"], "未记录仅用验证数据选择配置")
    checks = bundle["zero_check"]
    require(
        len({check["image"] for check in checks}) == len(checks) == 3
        and all(check["exact"] and check["max_abs_difference_8bit"] == 0 for check in checks),
        "λ=0 的三个逐像素一致性检查未全部通过",
    )
    benchmark = bundle["benchmark"]
    expected_benchmark = {
        (name, method, strength)
        for name in validation[:3]
        for method, strength in (("baseline", 0), (chosen["method"], chosen["lambda"]))
    }
    measured_benchmark = {(row["image"], row["method"], row["lambda"]) for row in benchmark}
    require(len(benchmark) == 6 and measured_benchmark == expected_benchmark, "端到端计时缺少完整的三对结果")

    names = plan["test_images"]
    require(all(re.fullmatch(r"\d+-\d+\.png", name) for name in names), "出现无效的 RDRF 文件名")
    scenes = {name.split("-")[0] for name in names}
    test = bundle["test_metrics"]
    require(
        len(names) == len(set(names)) == test["images"] == 277 and len(scenes) == test["scenes"] == 91,
        "测试清单与指标汇总的图像数或场景数不匹配",
    )
    expected_records = {Path(name).with_suffix(".json").name for name in names}
    for folder in (OUT / "baseline_metrics", OUT / "test" / "records"):
        require({path.name for path in folder.glob("*.json")} == expected_records, f"{folder.name} 的配对指标记录不完整")
    require({path.name for path in (OUT / "test" / "masks").glob("*.png")} == set(names), "E3 掩码预览的图像数不匹配")
    require(
        {path.name for path in (OUT / "test").glob("*_output.png")} == {Path(name).stem + "_output.png" for name in names},
        "E3 恢复图像数不匹配",
    )
    pairs = []
    for name in names:
        reference_name = Path(name).with_suffix(".json").name
        old = read_json(OUT / "baseline_metrics" / reference_name)
        new = read_json(OUT / "test" / "records" / reference_name)
        scene = name.split("-")[0]
        require(old["image"] == new["image"] == name and old["scene"] == new["scene"] == scene, f"{name} 的配对记录不一致")
        require(new["method"] == chosen["method"] and new["lambda"] == chosen["lambda"], f"{name} 的 E3 设置与锁定配置不一致")
        for _, path in result_paths(name):
            require(path.is_file() and path.stat().st_size > 0, f"缺少有效图像 {path}")
        require(
            all(row["metrics"]["psnr"] is not None and math.isfinite(row["metrics"]["psnr"]) for row in (old, new)),
            f"{name} 缺少用于排序的有效 Y-PSNR",
        )
        pairs.append((name, old["metrics"], new["metrics"]))
    require(test["region_metrics_use_fixed_gt_proxy"], "检测到区域评分定义不一致")
    for key, _, _ in METRICS:
        differences = [new[key] - old[key] for _, old, new in pairs if None not in (old[key], new[key])]
        actual_mean = test["paired_differences"][key]["paired_mean_delta"]
        require(
            (bool(differences) and actual_mean is not None and math.isclose(fmean(differences), actual_mean, rel_tol=1e-9, abs_tol=1e-12))
            or (not differences and actual_mean is None),
            f"测试汇总与逐图配对记录不一致 {key}",
        )
    return bundle, pairs


def test_table(test):
    lines = [
        "| 指标 | E2 | E3 | E3−E2 配对均值 | 按场景 Bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label, digits in METRICS:
        paired = test["paired_differences"][key]
        delta = number(paired["paired_mean_delta"], digits, signed=True)
        interval = paired["scene_bootstrap_95ci"]
        bounds = ", ".join(number(value, digits, signed=True) for value in interval) if interval is not None else None
        ci = f"[{bounds}]" if bounds else "—"
        before, after = (number(test[arm][key], digits) for arm in ("baseline", "mask_guided"))
        lines.append(f"| {label} | {before} | {after} | {delta} | {ci} |")
    return "\n".join(lines)


def validation_table(rows, selected):
    lines = [
        "| 掩码 | λ | 图数 | Y-PSNR ↑ | Y-SSIM ↑ | LPIPS ↓ | 可靠区 GT MAE ↓ | 可靠区 Sobel MAE ↓ | 保留误差比 ↓ | 整体阈值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        name = METHODS[row["method"]]
        if row == selected:
            name = f"**{name}**"
        if "passes_fidelity_constraints" in row:
            gate = "通过" if row["passes_fidelity_constraints"] else "超出容差"
        else:
            gate = "参照"
        values = [
            number(row[key], digits)
            for key, digits in (("psnr", 3), ("ssim", 5), ("lpips", 5), ("reliable_gt_mae", 6), ("reliable_sobel_mae", 6))
        ]
        values.extend((number(row.get("preservation_ratio"), 5), gate))
        lines.append(f"| {name} | {row['lambda']:g} | {row['images']} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def benchmark_table(rows, selected):
    lines = [
        "| 验证图 | E2 耗时（秒） | E3 耗时（秒） | E3−E2（秒） | E2 峰值（GiB） | E3 峰值（GiB） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    paired = {(row["image"], row["method"]): row for row in rows}
    times = []
    memory = []
    for name in sorted({row["image"] for row in rows}):
        e2, e3 = (paired[name, method] for method in ("baseline", selected["method"]))
        before, after = (row["end_to_end_seconds"] for row in (e2, e3))
        peak_e2, peak_e3 = (row["peak_allocated_gib"] for row in (e2, e3))
        times.append((before, after))
        memory.append((peak_e2, peak_e3))
        lines.append(f"| {name} | {before:.2f} | {after:.2f} | {after - before:+.2f} | {peak_e2:.3f} | {peak_e3:.3f} |")
    mean_e2, mean_e3 = (fmean(values) for values in zip(*times))
    max_e2, max_e3 = (max(values) for values in zip(*memory))
    lines.append(f"| 耗时均值及最高峰值 | {mean_e2:.2f} | {mean_e3:.2f} | {mean_e3 - mean_e2:+.2f} | {max_e2:.3f} | {max_e3:.3f} |")
    return "\n".join(lines)


def conclusion(test):
    pairs = test["paired_differences"]
    delta = {key: pairs[key]["paired_mean_delta"] for key in (
        "reliable_gt_mae", "reliable_sobel_mae", "psnr", "ssim", "lpips",
    )}
    if any(value is None for value in delta.values()):
        return "所需配对指标存在缺项，无法判定保留假设。"
    regional = delta["reliable_gt_mae"] < 0 and delta["reliable_sobel_mae"] < 0
    overall = delta["psnr"] >= 0 and delta["ssim"] >= 0 and delta["lpips"] <= 0
    local_change = "可靠区的 GT MAE 和有符号 Sobel MAE 均下降" if regional else "可靠区两项误差未同时下降"
    overall_change = "整体 Y-PSNR、Y-SSIM 和 LPIPS 的点估计均符合方向要求" if overall else "整体指标至少一项点估计退化"
    verdict = "本次图像恢复指标支持保留假设" if regional and overall else "本次图像恢复指标未支持完整的保留假设"
    return f"{verdict}。{local_change}，{overall_change}。效应大小和不确定性见配对置信区间。"


def sihan_section():
    folder = OUT / "sihan_comparison"
    protocol_path = folder / "scoring_protocol.json"
    if not protocol_path.is_file():
        return ""
    protocol = read_json(protocol_path)
    require(protocol["phase"] == "complete" and protocol["diffusion_seeds"] == [231]
            and protocol["images"] == 277 and protocol["scenes"] == 91
            and protocol["bootstrap_draws"] == 10000, "Sihan 口径评分未完整生成")
    def records(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    methods = {"E0": "E0 湿图", "E1": "E1 Stage I", "E2": "E2 原版 DiffUR3", "E3": "E3 掩码引导"}
    lines = [
        "## 官方主结果（Sihan 报告口径）", "",
        "以下四组使用同一批测试图。PSNR、SSIM 和 LPIPS 取 277 张图的均值。边缘误差和 SIFT 覆盖率取 91 个场景的等权均值。"
        "SIFT 先在每个场景内合计匹配点和参考关键点。本次扩散种子为 231。", "",
        "| 系统 | Y-PSNR ↑ (dB) | Y-SSIM ↑ | LPIPS-Alex ↓ | Sobel MAE × 1000 ↓ | SIFT 覆盖率 ↑ (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    scores = {r["method"]: r for r in records("summary.csv")}
    require(set(scores) == set(methods), "主表方法缺失")
    for key, name in methods.items():
        row = scores[key]
        require((row["images"], row["scenes"], row["replicates"]) == ("277", "91", "1"), "主表样本数不符")
        lines.append("| {} | {:.4f} | {:.5f} | {:.5f} | {:.4f} | {:.2f} |".format(
            name, float(row["y_psnr_image_mean"]), float(row["y_ssim_image_mean"]),
            float(row["lpips_alex_image_mean"]), 1000 * float(row["sobel_luma_l1_scene_mean"]),
            float(row["sift_coverage_pct_scene_mean"])))
    lines.extend(["", "下表先在每个场景内配对 E3 与 E2，再对场景等权平均。95% 区间来自 10,000 次按场景重采样，描述种子 231 下的场景差异。", "",
                  "| 指标 | E3−E2 场景均差 | 95% 置信区间 | 改善场景数 |", "|---|---:|---:|---:|"])
    contrasts = {r["metric"]: r for r in records("paired_contrasts.csv") if r["method"] == "E3" and r["reference"] == "E2"}
    for key, name, scale, digits in (
        ("y_psnr", "Y-PSNR ↑ (dB)", 1, 3), ("y_ssim", "Y-SSIM ↑", 1, 5), ("lpips_alex", "LPIPS-Alex ↓", 1, 5),
        ("sobel_luma_l1", "Sobel MAE × 1000 ↓", 1000, 3), ("sift_coverage_pct", "SIFT 覆盖率 ↑（百分点）", 1, 3),
        ("reliable_gt_mae", "可靠区 RGB GT MAE ↓", 1, 6), ("reliable_sobel_mae", "可靠区 Sobel MAE ↓", 1, 6),
        ("corrupted_psnr", "退化区 RGB-PSNR ↑ (dB)", 1, 3),
    ):
        row = contrasts[key]
        delta, lo, hi = (f"{float(row[k]) * scale:+.{digits}f}" for k in ("mean_delta", "ci_low", "ci_high"))
        lines.append(f"| {name} | {delta} | [{lo}, {hi}] | {row['improved_scenes']}/{row['paired_scenes']} |")
    if (float(contrasts["reliable_gt_mae"]["ci_low"]) > 0
            and float(contrasts["reliable_sobel_mae"]["ci_low"]) > 0
            and float(contrasts["y_psnr"]["ci_high"]) < 0):
        lines.extend(["", "掩码引导提高了可靠区域内的像素误差和边缘误差，并降低了全图 Y-PSNR。"
                      f"在 {contrasts['y_psnr']['paired_scenes']} 个场景中，只有 {contrasts['y_psnr']['improved_scenes']} 个的 Y-PSNR 得到改善。"
                      "这与验证集选择关闭引导的结果一致。"])
    figure_links = [(label, rel) for label, rel in (
        ("91 场景差值分布", "figures/official_scene_effects.png"), ("最高、中位和最低 Sobel 改善案例", "figures/qualitative_cases.png"),
        ("验证消融", "figures/validation_ablation.png")) if (folder / rel).is_file()]
    lines.extend(["", " · ".join(f"[{label}](sihan_comparison/{rel})" for label, rel in figure_links), ""])
    return "\n".join(lines) + "\n"


def report(bundle):
    plan, manifest = bundle["protocol"], bundle["manifest"]
    choice = bundle["selection"]
    selected = choice["selected"]
    test = bundle["test_metrics"]
    method, strength = METHODS[selected["method"]], selected["lambda"]
    abstention = choice["best_including_abstention_lambda"]
    limits = plan["selection"]
    proxies = plan["evaluation_proxy"]
    validation = validation_table(bundle["validation_metrics"], selected)
    timings = benchmark_table(bundle["benchmark"], selected)
    images, scenes = test["images"], test["scenes"]
    zero_images = "、".join(check["image"] for check in bundle["zero_check"])
    sources = "\n".join(f"| [{name}](../../{name}) | {digest} |" for name, digest in manifest["sources"].items())
    registration = "验证选优允许弃用引导时，λ=0 获选。" if abstention == 0 else f"验证选优允许弃用引导时，仍选择 λ={abstention:g}。"
    return f"""# Mask-Guided DiffUR3 实验报告

{conclusion(test)}

完整测试覆盖 RDRF 的 **{images} 张图、{scenes} 个场景**，已核对逐图 E2/E3 指标文件、E3 恢复图和掩码预览均为 {images} 份。E3 锁定 **{method}，λ={strength:g}**。查看[原图与同坐标裁剪](gallery.html)。

{sihan_section()}## 方法与数据

从湿图 X 和冻结后的 Stage I 输出 A 估计软可靠性掩码 M。像素值越高越信任湿图。Cross-estimate 使用 RGB 绝对差和两个有符号 Sobel 方向的亮度梯度差。Filtering 使用湿图亮度的 Sobel、5×5 局部方差和 σ=1、3 的高频残差。每个信号用训练校准集的第 95 百分位做归一化，截断至 [0,1] 后取均值，以 σ={plan['smoothing_sigma_pixels']:g} 像素 Gaussian 平滑，再取反。

用 {len(plan['train_scenes'])} 个训练场景各一张图做校准，按 8 像素网格采样统计百分位。留出的 {len(plan['validation_scenes'])} 个训练场景各取一张验证图，只用它们锁定方法和 λ。校准与验证拆分种子为 {plan['seed']}。作者发布的冻结权重使用官方训练划分训练。

两臂沿用冻结的发布权重，扩散随机种子 {plan['diffusion_seed']}、{plan['steps']} 步、{plan['tile_size']} 像素块和 {plan['tile_stride']} 像素步长。E3 在每步采样的 ControlNet Gate logit 上加 λ(1−2M)，其中 M 抗锯齿下采样到 latent 尺寸。掩码以浮点数参与推理，图册使用 8-bit 灰度预览。

λ=0 像素一致性检查通过。{zero_images} 的最大 8-bit 像素差均为 0。[原始检查记录](zero_check.json)

## 验证选择

保留误差比是可靠区 RGB GT MAE 和有符号 Sobel MAE 各自相对 E2 的比值的均值。整体阈值允许 Y-PSNR 最多下降 {limits['max_psnr_drop_db']:g} dB、LPIPS 最多上升 {limits['max_lpips_increase']:g}。通过整体阈值的正 λ 配置优先按保留误差比选。若全部超出容差，则仍测试比值最小的正 λ 配置。{registration}

{validation}

## 官方测试集补充（原 mask 协议的逐图均值）

对每张图计算 E3−E2，再用 {scenes} 个场景作为重采样单位做 5,000 次 Bootstrap，保留同场景的多张视图。整图 PSNR 和 SSIM 的主指标在 Y 通道上计算，RGB-PSNR 另列。区域像素误差和输入改变量在 [0,1] RGB 上计算，Sobel MAE 用 [0,1] 亮度的有符号水平、垂直梯度。区域指标在有该区域的图像上求均值。

{test_table(test)}

固定区域来自湿图与干净参考的逐像素平均绝对 RGB 差，经 σ=2 像素 Gaussian 平滑后，以 ≤{proxies['reliable_max']:g} 选可靠区，以 >{proxies['corrupted_min']:g} 选退化区。阈值区域是未经人工确认的评估代理，配准或曝光差也可能影响划分。GT 参与评分和代理区定义。掩码估计使用湿图和 Stage I。

判定看可靠区两项误差都下降，且全图 Y-PSNR、Y-SSIM 不下降、LPIPS 不上升。输入改变量反映调整幅度。GT 区域误差直接衡量与干净参考的距离。

## 端到端计时

在 {manifest['gpu']} 上测量验证清单的前三张图。每次包含读取湿图、重新执行 Stage I 及其 PNG 往返、E3 掩码估计、条件编码、{plan['steps']} 步采样、解码和结果写入。显存为 PyTorch 峰值 allocated GiB。计时样本量为三对。[逐图计时](benchmark.json)

{timings}

## 复现记录

[协议](protocol.json) · [校准尺度](scales.json) · [验证指标](validation_metrics.json) · [锁定配置](selection.json) · [测试指标](test_metrics.json) · [逐图 E2 指标](baseline_metrics/) · [逐图 E3 指标](test/records/) · [源码清单](manifest.json)

GPU 为 {manifest['gpu']}，PyTorch 为 {manifest['torch']}，CUDA 为 {manifest['cuda']}。协议 SHA-256 为 {manifest['protocol_sha256']}。

| 源文件 | 运行时记录的 SHA-256 |
|---|---|
{sources}
"""


def png_size(path):
    with path.open("rb") as image:
        header = image.read(24)
    require(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR", f"图像无有效 PNG 文件头 {path}")
    return unpack(">II", header[16:24])


def image_card(label, path, size, crop=None):
    relative = Path(os.path.relpath(path, OUT)).as_posix()
    source = escape(quote(relative, safe="/"), quote=True)
    text = escape(label)
    width, height = size
    picture = f'<img src="{source}" alt="{text}" width="{width}" height="{height}" loading="lazy">'
    if crop is None:
        frame = f'<a class="full" href="{source}">{picture}</a>'
    else:
        x, y, crop_w, crop_h = crop
        css = f"--ratio:{crop_w}/{crop_h};--zoom:{width / crop_w * 100:.8f}%;--left:{-x / crop_w * 100:.8f}%;--top:{-y / crop_h * 100:.8f}%"
        frame = f'<div class="crop" style="{css}">{picture}</div>'
    return f"<figure>{frame}<figcaption>{text}</figcaption></figure>"


def gallery(pairs):
    ranked = sorted(pairs, key=lambda row: (-(row[2]["psnr"] - row[1]["psnr"]), row[0]))
    examples = (("最高", ranked[0]), ("中位", ranked[len(ranked) // 2]), ("最低", ranked[-1]))
    panels = []
    for rank, (name, before, after) in examples:
        paths = result_paths(name)
        width, height = size = png_size(paths[0][1])
        require(all(png_size(path) == size for _, path in paths), f"{name} 的对照图尺寸不一致")
        crop_w, crop_h = min(width, 384), min(height, 256)
        x, y = (width - crop_w) // 2, (height - crop_h) // 2
        crop = (x, y, crop_w, crop_h)
        full_cards = "\n".join(image_card(label, path, size) for label, path in paths)
        crop_cards = "\n".join(image_card(label, path, size, crop) for label, path in paths)
        delta = after["psnr"] - before["psnr"]
        panels.append(f"""
<section aria-label="{rank}变化样本">
  <h2>{rank} ΔY-PSNR · <code>{escape(name)}</code></h2>
  <p>E2 {before['psnr']:.3f} dB · E3 {after['psnr']:.3f} dB · Δ {delta:+.3f} dB</p>
  <div class="images">{full_cards}</div>
  <details open>
    <summary>同坐标裁剪 · x={x}, y={y} · {crop_w} × {crop_h} px</summary>
    <div class="images">{crop_cards}</div>
  </details>
</section>""")
    return """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mask-Guided DiffUR3 测试对照</title>
<style>
  :root { color-scheme: light; font-family: "Inter", "Microsoft YaHei", system-ui, sans-serif; color: #1b2926; background: #f4f6f3; }
  body { margin: 0; }
  main { max-width: 1500px; margin: 0 auto; padding: clamp(1rem, 3vw, 2.75rem); }
  h1 { margin: .5rem 0; font-size: clamp(1.65rem, 3vw, 2.7rem); }
  p { color: #40534b; line-height: 1.6; }
  a { color: #065747; }
  section { padding: clamp(.8rem, 2vw, 1.5rem); margin-block: 1.5rem; background: white; border: 1px solid #d9e1db; border-radius: .5rem; }
  h2 { margin: 0; }
  .images { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: .65rem; }
  figure { margin: 0; min-width: 0; }
  figcaption { margin: .4rem 0 .65rem; font-size: .85rem; text-align: center; }
  .full { display: block; }
  .full img { display: block; width: 100%; height: auto; }
  .crop { position: relative; aspect-ratio: var(--ratio); overflow: hidden; }
  .crop img { position: absolute; top: var(--top); left: var(--left); width: var(--zoom); height: auto; max-width: none; }
  summary { cursor: pointer; padding: .65rem 0; color: #065747; }
  @media (max-width: 940px) { .images { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
  @media (max-width: 500px) { .images { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
</head>
<body><main>
<a href="REPORT.md">实验报告</a>
<h1>Mask-Guided DiffUR3 测试对照</h1>
<p>按全部测试图的 E3−E2 Y-PSNR 差异取最高、中位和最低样本。掩码白色表示更信任湿图 X，黑色表示更信任 Stage I A。点击整图可打开对应源图。</p>
""" + "\n".join(panels) + "\n</main></body></html>\n"


def main():
    try:
        bundle, pairs = complete_inputs()
        report_text, gallery_text = report(bundle), gallery(pairs)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"未生成实验报告。{error}") from None
    for name, content in (("REPORT.md", report_text), ("gallery.html", gallery_text)):
        target = OUT / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
        print(target)


if __name__ == "__main__":
    main()
