# MaskDrift-DiffUR³

**Restoring images through wet glass** · COMPSCI 302 Computer Vision · Sihan Yao and Hanyang Wang

Raindrops hide parts of a scene, and reflections superimpose another scene on the same photograph. We study how much of a diffusion model’s correction to keep when it removes these distortions but also shifts an edge. We evaluate each restoration against a clean photograph of the same scene from the RDRF dataset.

![Wet-glass restoration pipeline showing Stage I, the diffusion gate, fixed and learned two-band fusion, and the one-pass student](docs/figures/architecture.png)

## Method

**Restoration and mask guidance.** We use DiffUR³ and its paired RDRF benchmark (Liu et al., 2026). Its first stage, DRSformer (Chen et al., 2023), produces an initial restoration, *A*. The diffusion stage conditions on the wet image and *A* to produce a second restoration, *D*. We run the unmodified DiffUR³ baseline at both 10 and 50 denoising steps to compare each fusion method with diffusion at the same step count. We also test whether a reliability mask can guide the internal gate toward wet-image features in reliable regions. The fusion experiments use the original gate (λ = 0).

**Fusion and student training.** We split the correction *D − A* into broad and fine changes. Fixed fusion adds the full broad change and half the fine change to *A*. Learned fusion predicts a weight for each band at each pixel, with an option to share a weight across bands. The one-pass student takes the wet image and *A*. We train it on clean references and test whether adding the fixed 10-step fusion result as a teacher improves its predictions. The drifting variants adapt the objective of Deng et al. (2026) to spatial features from a frozen VGG16 encoder.

## Data and checkpoints

### RDRF photographs

We use the [RainDrop and ReFlection (RDRF) dataset](https://github.com/hezw2016/RDRF-dataset) from Liu et al. One clean reference can correspond to several photographs of the same scene taken through glass with different raindrop and reflection patterns. For example, `001-002.png` and `001-003.png` share the reference `001.png`.

The [example crop](examples/README.md) below shows photo 057-001. RDRF supplies the first and last images. We generated the middle two with the released DiffUR³ models.

| Wet input | Stage I | Stage II, 50 steps | Clean reference |
| :---: | :---: | :---: | :---: |
| ![Wet glass in front of a railing](examples/057-001/wet.png) | ![Initial DRSformer restoration](examples/057-001/stage1.png) | ![Diffusion refinement after 50 steps](examples/057-001/diffur3_50.png) | ![Paired clean view of the railing](examples/057-001/gt.png) |

We split `RDRF-training` **by scene** to keep photos sharing a clean reference together. Both studies used the same 192 scenes for fitting and the same 24 for validation. The table counts wet photos.

| Purpose | Scenes | Mask experiment | Fusion and students |
| --- | ---: | --- | --- |
| Fitting | 192 | 192 photos to calibrate the masks | 1,536 photos to train the learned models |
| Validation | 24 | 24 photos to compare gate settings | 72 photos to select checkpoints and fit the global blend |
| Final scoring on `RDRF-testing` | 91 | 277 photos | The same 277 photos |

The [development list](fusion/splits/development.csv) and [official test list](fusion/splits/official_test.csv) identify the exact fusion and student pairs. The [mask protocol](gate/experiment.py) samples one view per training and validation scene with seed 302.

### Where the weights come from

We kept the four [pretrained checkpoints distributed by the DiffUR³ authors](https://github.com/XingyuLiu00/DiffUR3#-pre-trained-models) frozen throughout our experiments.

| File in `weights/` | Role |
| --- | --- |
| `stage1.pth` | DRSformer produces the initial restoration *A*. |
| `v2-1_512-ema-pruned.ckpt` | Stable Diffusion 2.1 provides the backbone for Stage II. |
| `stage2.pt` | DiffUR³’s ControlNet guides diffusion using the wet photo and *A*. |
| `fidelity_encoder.pt` | The fidelity encoder helps preserve local details during refinement. |

**What we trained.** We trained five fusion and residual variants and six one-pass students from scratch on RDRF. The repository does not include their trained weights. The [training code](fusion/train.py) saves the model with the lowest validation loss as `best.pt` and saves `last.pt` to resume training.

Mask guidance and fixed fusion require no additional trained weights. For teacher-guided students, the output of fixed 10-step fusion serves as an extra training target alongside the clean photo. There is no separate teacher checkpoint.

For the feature and drifting losses, we used frozen ImageNet VGG16 weights from torchvision. For evaluation, we used LPIPS with pretrained AlexNet. See [setup](SETUP.md) for offline use.

## Results on RDRF

### Reliability mask

**Validation favored the original gate (λ = 0).** On 24 held-out scenes, filtering at λ = 0.5 gave the lowest reliable-region error among the six guided settings. Even at that strength, Y-PSNR fell by **0.6423 dB** and the reliable-region error ratio reached **1.073**, a 7.3% increase over the original gate.

| Gate setting | λ | Y-PSNR (dB) ↑ | LPIPS ↓ | Reliable-region error ratio ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original gate | 0 | **34.1226** | **0.05055** | **1.000** |
| Filtering | 0.5 | 33.4803 | 0.05224 | 1.073 |
| Filtering | 1 | 30.5148 | 0.08486 | 1.447 |
| Filtering | 2 | 23.3918 | 0.24351 | 3.178 |
| Cross-estimate | 0.5 | 33.3773 | 0.05249 | 1.080 |
| Cross-estimate | 1 | 28.7859 | 0.10160 | 1.725 |
| Cross-estimate | 2 | 22.9690 | 0.25453 | 3.353 |

The ratio averages the relative color and edge errors in regions where the wet input is already close to the clean reference. The validation rule allowed at most a 0.05 dB loss in Y-PSNR and a 0.002 increase in LPIPS. All six guided settings exceeded the Y-PSNR limit.

**Official test.** Across 277 photos, filtering at λ = 0.5 increased both color and edge error in reliable regions relative to the original gate. Both runs used diffusion seed 231.

### Fusion and one-pass students

**Fixed 10-step fusion was 4.06× faster than 50-step DiffUR³** in our TITAN RTX timing run (19.64 vs. 79.82 seconds per photo). On **277 official test photos from 91 scenes**, it also improved Y-PSNR by **0.2408 dB**. With diffusion held at 10 steps, adding fusion raised Y-PSNR from 29.4161 to 29.5924 dB. Learning separate weights for the two bands gave the highest Y-PSNR in the table. [Official test results](docs/results/official-test.csv)

**The one-pass student skipped diffusion and ran in 0.365 seconds per photo**, a **53.8× speedup** over its fixed 10-step teacher. That speed came with a quality cost. The teacher-trained drifting student finished **0.7772 dB below its teacher**, close to Stage I. In the separate one-step comparison, the student was **16.4× faster** than fixed one-step fusion (5.991 seconds per photo). The original runs measured timing and restoration quality separately. [Timing and evaluation protocol](docs/results/README.md)

| Method | Y-PSNR (dB) ↑ | Y-SSIM ↑ | LPIPS ↓ | SIFT coverage ↑ |
| --- | ---: | ---: | ---: | ---: |
| Stage I | 28.8154 | 0.93536 | 0.09246 | 45.80% |
| DiffUR³ baseline, 10 steps | 29.4161 | 0.93611 | 0.08517 | 40.70% |
| **Fixed two-band fusion, 10 steps** | **29.5924** | **0.94090** | **0.07934** | **45.42%** |
| DiffUR³ baseline, 50 steps | 29.3516 | 0.93723 | 0.08070 | 40.72% |
| **Two learned maps, 50 steps** | **29.6010** | **0.94197** | **0.07458** | **46.42%** |
| Teacher-trained drifting student | 28.8152 | 0.93535 | 0.09250 | 45.80% |

The table uses image means for Y-PSNR, Y-SSIM and the LPIPS perceptual metric (Zhang et al., 2018), and scene means for SIFT coverage.

## Repository layout

```text
MaskDrift-DiffUR3/
├── fusion/                Baseline inference, fixed blends, learned maps and students
│   ├── blend.py           Fixed two-band fusion and scalar blending
│   ├── models.py          Learned fusion maps and the one-pass student
│   ├── train.py           Training and checkpoint selection
│   └── reproduce.py       Run the fusion and student comparison
├── gate/                  Stage II reliability-mask experiment
│   ├── masks.py           Filtering and cross-estimate masks
│   ├── diffur3.patch      Apply the reliability mask inside DiffUR³
│   └── experiment.py      Calibrate masks, select the strength and score the test set
├── examples/057-001/      Wet crop, Stage I and diffusion predictions, clean reference
├── demo.py                Run fixed fusion on the example crop
├── scripts/               Download experiment assets and check the mask decision
├── tests/                 Automated checks for restoration, metrics and the demo
├── presentation/          Final project slides (PDF)
├── docs/
│   ├── figures/           Pipeline drawing and restoration comparisons
│   └── results/           Official test and mask validation tables
├── environment.yaml       Conda environment for GPU experiments
└── SETUP.md               Installation, weights and RDRF data preparation
```

## Try it on one photo

With Python 3.10 or later, run these commands from the repository root. The CPU demo computes fixed fusion from the two baseline predictions included with the example.

```sh
python -m pip install numpy Pillow opencv-python-headless
python demo.py
```

Open `runs/demo/comparison.png` to see the wet input, Stage I, 50-step diffusion, your fused output and the clean reference side by side. [Example crop details](examples/README.md)

## Reproduce the experiments

For the full GPU runs, follow the [setup guide](SETUP.md) to install the environment and check out DiffUR³. Then run this command from the repository root to fetch the [two RDRF archives](https://github.com/hezw2016/RDRF-dataset#download) and the four baseline checkpoints. The [download script](scripts/prepare_assets.py) puts them under `data/` and `weights/`.

```sh
python scripts/prepare_assets.py --weights --data training testing
```

The [fusion and student run](fusion/README.md) trains each learned variant and saves its selected checkpoint at `runs/fusion/training/t<seed>/<variant>/best.pt`. To include the separate one-step sampler comparison, append `--include-one-step`.

```sh
python -m fusion reproduce --data data --repo external/DiffUR3 --checkpoints weights --out runs/fusion
```

The mask experiment calibrates both estimators, validates seven gate settings and compares the selected positive setting with the original gate on the official test at seed 231. To check the decision directly from the saved validation scores, run `python scripts/check_gate_validation.py`. [Mask experiment commands](gate/README.md)

```sh
python -m gate reproduce
```

## Visual comparisons

**Filtering mask.** In validation photo 008-029, the filtering mask assigns high reliability to much of the sky and lower reliability to the railing. Brighter pixels give the wet-image features more weight in the Stage II gate.

![Wet photo 008-029 beside its grayscale filtering mask. The sky is bright in the mask and the railing is darker.](docs/figures/reliability-map.png)

**Effect of mask guidance.** Official-test photo 042-007 had the largest increase in whole-image edge error with filtering at λ = 0.5. The three crops show the same tree canopy, from left to right, with the original gate, with mask guidance, and in the clean reference.

![Matched tree-canopy crops from photo 042-007 using the original gate and mask-guided gate, alongside the clean reference.](docs/figures/mask-guidance.png)

**Learned fusion.** Photo 091-005 is the median case by change in Sobel error for two learned maps with a residual, compared with DiffUR³-50.

![Matched crops comparing learned fusion, the diffusion baseline and the clean reference](docs/figures/learned-fusion.png)

**One-pass student.** On photo 015-001, the fixed 10-step teacher preserves detail the student misses.

![Stage I, fixed 10-step teacher, student and clean reference](docs/figures/fusion-student.png)

The gallery records the image IDs and how each example was selected. [Figure provenance](docs/figures/README.md)

## Individual contributions

- **Sihan Yao** proposed the project, developed the fixed and learned fusion methods, and led the drifting-based student experiments.
- **Hanyang Wang** led the Stage II reliability-mask experiments, evaluated the two mask estimators, and prepared the presentation.

## References

1. Xingyu Liu, Zewei He, Yu Chen, Chunyu Zhu, Zixuan Chen, Xing Luo, and Zhe-Ming Lu. ECCV 2026. [Unified Removal of Raindrops and Reflections: A New Benchmark and A Novel Pipeline](https://arxiv.org/abs/2603.16446)
2. Mingyang Deng, He Li, Tianhong Li, Yilun Du, and Kaiming He. NeurIPS 2026. [Generative Modeling via Drifting](https://arxiv.org/abs/2602.04770)
3. Xiang Chen, Hao Li, Mingqiang Li, and Jinshan Pan. CVPR 2023. [Learning a Sparse Transformer Network for Effective Image Deraining](https://arxiv.org/abs/2303.11950)
4. Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. CVPR 2018. [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/abs/1801.03924)

[Code, data and contributor credits](ATTRIBUTION.md)
