# MaskDrift-DiffUR³

**Restoring images through wet glass** · COMPSCI 302 Computer Vision · Sihan Yao and Hanyang Wang

Raindrops hide parts of a scene, and reflections superimpose another scene. Diffusion can recover broad appearance while moving a real edge. Our project asks where to trust diffusion, how to keep the useful detail from the initial restoration, and whether a one-pass student can learn the same correction.

## Try it on one photo

With Python 3.10 or later, run these commands from the repository root. The demo needs no GPU, model download or dataset download.

```sh
python -m pip install numpy Pillow opencv-python-headless
python demo.py
```

Open `runs/demo/comparison.png` to see the wet photo, Stage I, diffusion, a newly computed fixed blend and the clean reference side by side. This small [RDRF example](examples/README.md) comes with cached baseline predictions. To restore raw photos or train models, follow [SETUP.md](SETUP.md).

## How the system works

![Architecture showing the DiffUR³ backbone, reliability mask inside its gate, two-band fusion and one-pass student](docs/figures/architecture.png)

[Vector diagram](docs/figures/architecture.pdf) · [Editable LaTeX/TikZ source](docs/figures/architecture.tex)

| Experiment | What changes |
| --- | --- |
| Baseline | The published DRSformer produces an initial image **A**. DiffUR³ conditions on the wet photo **X** and **A** to produce a second image **D**. We compare Stage I alone with different diffusion step counts. |
| Reliability mask | Hanyang's experiment biases the internal Stage II gate using a reliability estimate. A strength of zero preserves the original gate. |
| Fixed blending | Sihan's fixed two-band method separates **D − A** into broad and fine changes with a Gaussian filter. It adds the full broad change and half the fine change back to **A**. A half blend and a constant global weight provide simpler comparisons. |
| Learned blending | A network predicts a weight at each pixel. One version shares a weight across both frequency bands. Another learns separate weights. The experiments also test adding a residual. |
| Student training | A one-pass network takes **X** and **A**. It learns from either clean references or the fixed 10-step teacher using supervised, feature or drifting objectives. Once trained, the student runs without Stage II. |

## Reproduce the experiments

The [setup guide](SETUP.md) covers the environment, the public dataset and checkpoints. The [fusion and student guide](fusion/README.md) gives individual commands for caching baselines, fitting models, predicting and scoring. To run the main fusion and student comparison after setup, run

```sh
python -m fusion reproduce --data data --repo external/DiffUR3 --checkpoints weights --out runs/fusion
```

The main experiment trains and tests on distinct partitions. Its saved split IDs cover 1,536 fitting photos from 192 scenes, 72 development-validation photos from 24 other scenes, and all 277 official test photos from 91 scenes. The two development partitions come from the upstream model's training split. Only the official test measures generalization beyond that split. The separate one-step sampler experiment is available via `--include-one-step`.

For Hanyang's experiment, follow the [mask-guidance guide](gate/README.md). The original two estimators generate soft masks for a patched Stage II gate. Calibration and validation use the training release. The official paired comparison uses a matched 50-step baseline at seed 231. With no GPU, run `python scripts/check_gate_validation.py` to verify the selection decision directly from the recorded validation table.

After the same data and weight setup, regenerate the mask experiment with

```sh
python -m gate reproduce
```

## Repository layout

| Location | Start here for |
| --- | --- |
| [SETUP.md](SETUP.md) and [environment.yaml](environment.yaml) | GPU environment, model weights, paired images and split preparation |
| [demo.py](demo.py) and [examples/](examples/) | One runnable photo comparison |
| [fusion/](fusion/) | Baselines, fixed blends, learned maps, student training and evaluation |
| [gate/](gate/) | The original Stage II patch, filtering and cross-estimate masks, matched baseline and validation/test experiment |
| [scripts/](scripts/) and [tests/](tests/) | Asset preparation, the gate decision check and automated tests |
| [docs/](docs/) | Architecture source, annotated examples and reference results |

## What we found

On the official test, **fixed 10-step fusion** improved Y-PSNR by 0.2408 dB over the 50-step diffusion baseline. Learned two-map fusion gave the highest Y-PSNR among the rows shown. The teacher-trained drifting student finished 0.7772 dB behind its teacher and very close to Stage I. In the separate mask experiment every positive strength failed the validation fidelity rule, so the original gate remained the preferred setting.

| Historical method | Y-PSNR ↑ | Y-SSIM ↑ | LPIPS ↓ | SIFT coverage ↑ |
| --- | ---: | ---: | ---: | ---: |
| Stage I | 28.8154 | 0.93536 | 0.09246 | 45.80% |
| DiffUR³, 50 steps | 29.3516 | 0.93723 | 0.08070 | 40.72% |
| Fixed two-band, 10 steps | 29.5924 | 0.94090 | 0.07934 | 45.42% |
| Two learned maps, 50 steps | 29.6010 | 0.94197 | 0.07458 | 46.42% |
| Teacher-trained drifting student | 28.8152 | 0.93535 | 0.09250 | 45.80% |

[Full official test table](docs/results/official-test.csv) · [Mask validation table](docs/results/gate-validation.csv) · [Averaging rules, timing and limitations](docs/results/README.md)

### What the changes look like

**Learned fusion.** Scene 091-005 is the median case for the archived two-map-plus-residual comparison with DiffUR³-50.

![Aligned crops from wet input through learned fusion and reference](docs/figures/learned-fusion.png)

**Student limitation.** On 015-001 the teacher preserves detail the one-pass student misses.

![Stage I, fixed 10-step teacher, student and clean reference](docs/figures/fusion-student.png)

**Mask guidance.** [See the wet photo and filtering mask for 008-029](docs/figures/reliability-map.png). On official-test scene 042-007, shown below, the guided output had the largest increase in edge error. Read this failure example alongside the validation averages.

![Original gate compared with the guided output and clean reference](docs/figures/mask-guidance.png)

[Figure provenance and selection](docs/figures/README.md) · [Upstream code and data](ATTRIBUTION.md)
