# Mask-guided DiffUR³

This experiment adds a reliability map to the frozen DiffUR³ gate. The
filtering estimator uses the wet photo's edges, local variance and
high-frequency residuals. The cross-estimate uses aligned wet and Stage I
color and gradient differences. Both estimators output a soft mask whose
brighter areas give more weight to wet-image features. The gate uses
`lambda * (1 - 2 * mask)` as a logit bias. At `lambda = 0` it uses the
released gate.

- `diffur3-mask-guidance.patch` adds the mask to inference, tiled sampling
  and the diffusion gate.
- `mask_experiment.py` calibrates the two estimators, validates seven
  settings and scores the official test. `mask_experiment_utils.py` contains
  the estimators and region metrics.
- `reproduce_diffur3.py` generates the matched 50-step baseline and
  Stage I outputs used by the experiment.
- `tests/` checks gate behavior, mask I/O and tiled alignment.

## Set up

Run these commands from this directory with Python 3.11 in an isolated
environment. The experiment uses a CUDA-capable PyTorch installation.

```bash
git clone https://github.com/XingyuLiu00/DiffUR3.git DiffUR3
git -C DiffUR3 checkout --detach ea1696bdceb6362d0d29d23f38516c7971f934d8
git -C DiffUR3 apply --check ../diffur3-mask-guidance.patch
git -C DiffUR3 apply ../diffur3-mask-guidance.patch
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Use PyTorch's built-in SDPA backend for the matched experiment. Set
`ATTN_MODE=sdp` in your shell (`export ATTN_MODE=sdp` in Bash or
`$env:ATTN_MODE = "sdp"` in PowerShell).

Put the four released checkpoints (`stage1.pth`, `stage2.pt`,
`fidelity_encoder.pt` and `v2-1_512-ema-pruned.ckpt`) in
`DiffUR3/pretrained_models/`. For the full experiment, arrange the
official data under `RDRF/RDRF-training/{LQ,GT}` and
`RDRF/RDRF-testing/{LQ,GT}`. See the
[DiffUR³ release](https://github.com/XingyuLiu00/DiffUR3/tree/ea1696bdceb6362d0d29d23f38516c7971f934d8)
and the [RDRF dataset](https://github.com/hezw2016/RDRF-dataset).

## Run

Generate the matched baseline first, then calibrate, validate and test the
mask. These commands write to `output/diffur3_rdrf/` and
`output/mask_guided/`.

```bash
python reproduce_diffur3.py --skip-evaluation
python mask_experiment.py --phase all
python report_mask_experiment.py
```

The experiment checks three zero-strength predictions against the baseline.
Validation compares both estimators at strengths 0.5, 1 and 2 against
the original gate. On the official test it compares the positive candidate
selected on validation with the matched unguided result. Use separate
`--phase validate` and `--phase test` runs to keep the validation and test
stages separate.

To use an existing grayscale mask on an input image, run the patched
DiffUR³ CLI with `--reliability_mask` and `--mask_strength`.
For a directory of inputs, the CLI matches mask and input filename stems.
Each mask must match the input dimensions.

Run the unit tests without checkpoints or images.

```bash
cd DiffUR3
python -m unittest discover -s ../tests -v
```

## Optional paired scoring and figures

The comparison scripts reuse the group's `drift_experiment` evaluation
package for signed Sobel, SIFT and paired scene statistics. Place that
study at `partner_handoff/cs302_complete_study/` under this directory to
run the optional comparison after the official test.

```bash
python score_mask_sihan.py --phase complete
python plot_mask_sihan.py
```

The DiffUR³ sources modified by the patch are from
[Xingyu Liu and collaborators](https://github.com/XingyuLiu00/DiffUR3)
and use the GNU GPL v3. The upstream license is in
[`LICENSE.diffur3`](LICENSE.diffur3).
