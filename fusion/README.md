# Reproduce Sihan's fusion and student experiments

Run these commands from the repository root after following [setup](../SETUP.md). For a quick visual example without weights, run `python demo.py`. It applies the same fixed fusion function used in the experiment.

## Which method do I run?

| Slide 9 row | Method | Inputs at prediction |
|---|---|---|
| Wet input / Stage I | `input`, `stage1` | Wet photo / first-stage prediction |
| Original DiffUR³ | `diffur3_10`, `diffur3_50` | Original refinement using 10 or 50 steps |
| Half blend | `half_10`, `half_50` | Equal mixture of Stage I and diffusion RGB |
| Global blend | `global_50` | Stage I and D50, with one validation-fitted weight |
| Fixed two-band | `fixed_10`, `fixed_50` | Stage I and diffusion; no learned weights |
| One tied map / two maps | `tied`, `two_map` | Wet input, Stage I and D50 |
| Learned residual ablations | `tied_residual`, `two_map_residual`, `diffusion_residual` | Same three images |
| One-pass student | `clean_supervised`, `clean_feature`, `clean_drift`, `teacher_supervised`, `teacher_feature`, `teacher_drift` | Wet input and Stage I only |

For Stage I output A and diffusion output D, the broad correction is L = Gaussian(D − A), with σ = 8, a 49 × 49 kernel and reflected borders. The detail correction is H = D − A − L. Fixed fusion returns A + L + 0.5 H, clipped and rounded to RGB. The learned map predicts one or two spatial sigmoid weights and returns A + w₁ L + w₂ H. The residual ablations optionally add a bounded RGB correction. An untrained map starts at w₁ = w₂ = 0.5.

The student learns a residual on top of Stage I. Its loss is RGB L1 + 0.1 × luminance Sobel L1. The teacher variants add 0.5 × RGB L1 to the frozen fixed-10 target. Feature and drifting variants add their respective VGG16 loss weighted by 0.01. The clean image and teacher are training targets. Neither is needed to run a trained student.

## Full slide-9 run

Use a CUDA GPU, the four official DiffUR³ checkpoints, extracted RDRF data, and enough disk space for full-resolution caches. Frozen VGG16 and LPIPS AlexNet may download weights on first use.

```bash
python -m fusion reproduce --data data --repo external/DiffUR3 --checkpoints weights --out runs/fusion
```

This selects the archived 1,536 training views from 192 scenes and 72 validation views from 24 other scenes. It trains 11 variants with seeds 302, 303 and 304, using development diffusion seed 231. Each fit uses Adam (0.0003), 6,000 updates, batch size 1, aligned 256-pixel crops, and validation every 1,000 updates. The selected checkpoint minimizes scene-mean validation RGB + Sobel loss. The global scalar is fitted on validation images only. For reference the archived scalar was 0.73596043.

The runner then evaluates 277 official test images from 91 scenes, using diffusion seeds 231, 232 and 233. A student's predictions are shared across diffusion seeds. A fixed blend needs no training seeds. These equivalent runs are computed once. `summary.csv` contains the paper-style image means for Y-PSNR, Y-SSIM and AlexNet LPIPS. Sobel (×1,000) and SIFT coverage (%) use equal scene weights. `replicates.csv` shows the individual seed results. `metrics/` holds the per-image data. Use `--keep-predictions` to retain every output PNG.

For a smaller four-method panel, run the command below. One seed per stage gives a shorter experiment and will differ from the full repeated-seed table.

```bash
python -m fusion reproduce --data data --repo external/DiffUR3 --checkpoints weights --out runs/subset --methods stage1 fixed_10 two_map teacher_supervised --train-seeds 302 --diffusion-seeds 231
```

Add `--include-one-step` for the separate D1 and fixed-1 follow-up. The adapter takes one terminal-timestep epsilon update with the released weights. The historical one-step LPIPS run had a different Stage I anchor. Recompute all candidates in one environment for a like-for-like comparison. Runtime claims in the slides are historical end-to-end TITAN RTX measurements. Cache timing includes file I/O and cannot establish those speed ratios.

The mask study shares the 24 validation scenes and the official test set. It uses one validation view per scene and one diffusion seed. Fusion uses three validation views per scene and three official diffusion seeds. Keep the patched mask checkout and its outputs separate from the unmodified checkout and caches used here.

## Run just one part

**Prepare the exact split and baseline cache.** The split CSVs carry the archived image IDs and filenames. Keep the original RDRF folders and filenames under `data/{RDRF-training,RDRF-testing}/{LQ,GT}`.

```bash
python -m fusion prepare --data data --split development --out runs/dev.json
python -m fusion cache --manifest runs/dev.json --repo external/DiffUR3 --checkpoints weights --cache-root runs/cache-dev --steps 10 50 --seed 231 --cache-train-diffusion --resume
```

The cache stores `stage1/ID.png` and `diffur3_K/ID_output.png`. Stage I is deliberately rounded to uint8 before refinement, matching the archived experiment. `--resume` reuses valid predictions if provenance matches. Original study caches with these filenames can be passed directly to training or prediction. Use a fresh directory if regenerating them with this release.

**Run a fixed blend or train a model.** The bundled images are sufficient for the first command. Training requires the development manifest and baseline cache above.

```bash
python -m fusion blend --stage examples/057-001/stage1.png --diffusion examples/057-001/diffur3_50.png --out runs/fixed.png
python -m fusion train --manifest runs/dev.json --cache runs/cache-dev --variant two_map --out runs/two_map --device cuda
python -m fusion train --manifest runs/dev.json --cache runs/cache-dev --variant teacher_drift --out runs/student --device cuda
python -m fusion predict --method teacher_drift --checkpoint runs/student/best.pt --wet examples/057-001/wet.png --stage examples/057-001/stage1.png --out runs/student.png
```

Checkpoints preserve `config` and `model` keys and are compatible with the original main-study `best.pt` files. Pretrained student and learned fusion checkpoints are not included. Existing matches resume from `last.pt`. A changed fit needs a new output folder.

**Score a directory of predictions.** Generate the test cache with the same `cache` command, using the official-test manifest and a separate cache directory. Training diffusion is unnecessary on test data.

```bash
python -m fusion prepare --data data --split official_test --out runs/test.json
python -m fusion cache --manifest runs/test.json --repo external/DiffUR3 --checkpoints weights --cache-root runs/cache-test --steps 10 --seed 231 --resume
python -m fusion predict --method fixed_10 --manifest runs/test.json --cache runs/cache-test --out runs/test-fixed
python -m fusion evaluate --manifest runs/test.json --predictions runs/test-fixed --repo external/DiffUR3 --out runs/fixed-metrics
```

The evaluator reads one `ID.png` per test image at original resolution. `--skip-lpips` is provided for offline checks. SIFT uses a 0.75 ratio test and accepts correspondences within 3 pixels of the aligned reference. A scene with no reference keypoints has undefined coverage and is excluded from the SIFT scene mean.

## Code guide

| File | Role |
|---|---|
| `prepare.py`, `splits/` | Rebuild portable train/validation and official test manifests |
| `cache.py`, `one_step.py` | Run original Stage I and diffusion, including the one-step follow-up |
| `blend.py`, `models.py` | Fixed and learnable fusion, one-pass student |
| `images.py`, `losses.py`, `train.py` | Aligned crops, training objectives, validation and checkpointing |
| `predict.py`, `evaluate.py` | Restore full images and compute the five reported metrics |
| `reproduce.py` | Run all requested methods and summarize their seed repeats |

Run `python -m unittest discover -s tests -p test_fusion.py -v` for the small CPU tests. The tests include two real optimizer updates on synthetic pixels, checkpoint reload, and a student prediction after deleting the fixture's diffusion files.
