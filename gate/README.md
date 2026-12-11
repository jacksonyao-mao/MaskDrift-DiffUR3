# Hanyang Wang's reliability-guided gate

This is the internal Stage II mask experiment from slides 3–7. The [original implementation](https://github.com/jacksonyao-mao/MaskDrift-DiffUR3/tree/50e4bda/mask_guided) supplies the estimators, inference patch, selection protocol, evaluation and tests. The shared CLI accepts the same data and weight directories as the fusion experiments.

## Run

Complete [SETUP.md](../SETUP.md) to install dependencies, fetch the four released checkpoints, get the pinned DiffUR³ checkout and unpack both RDRF splits. From the project root, run

```sh
python -m gate setup
python -m gate test
python -m gate reproduce
python scripts/check_gate_validation.py runs/gate/validation_metrics.json
python -m gate figures
```

Setup makes a separate `external/DiffUR3-mask` checkout from the local pinned `external/DiffUR3`. The tests use CPU tensors and synthetic images. Reproduction runs the original 50-step model over 277 images and the entire mask study on CUDA. It can take many GPU hours. To run in stages, use

```sh
python -m gate baseline
python -m gate experiment --phase validate
python -m gate experiment --phase test
```

Use `python -m gate baseline --limit 1` for a single-image GPU smoke test. The full baseline must be available before the three-image zero-strength check. `--data`, `--weights`, `--source`, `--patched`, `--baseline` and `--output` can be set for the relevant commands. Run `python -m gate reproduce --help` for the defaults.

## What happens

1. [baseline.py](baseline.py) runs the unmodified DiffUR³ model with 50 diffusion steps, seed 231, 640-pixel tiles and a 320-pixel stride. It saves both Stage I PNGs and complete outputs under `runs/gate-baseline/`.
2. [masks.py](masks.py) computes the filtering estimator from local wet-image edges, variance and high-frequency residuals. The cross-estimate uses color and gradient disagreement between the wet image and Stage I. Training-only 95th percentiles normalize each signal. Both estimators smooth the averaged signal and invert it so a bright mask means higher reliability.
3. [diffur3.patch](diffur3.patch) injects `λ(1 − 2M)` into the gate logit. It aligns the mask with the latent tiles and preserves the released calculation at λ = 0. The original mask I/O tests prompted a compatibility fix for older Pillow versions that expose 16-bit grayscale PNGs as mode `I`.
4. [experiment.py](experiment.py) checks exact eight-bit agreement at λ = 0 on three official inputs. It calibrates with one view from each of 192 training scenes. On one held-out view from each of 24 other scenes it compares the original gate with both estimators at λ = 0.5, 1 and 2. The original run selected filtering at λ = 0.5 for the positive test comparison, although all six positive settings failed the fidelity rule. A new run selects its candidate from its own validation results.
5. The selected setting is compared with the matched baseline on the 277 official test photos from 91 scenes. Region errors use a fixed wet-versus-reference proxy for reliability. Ground truth is used for evaluation only. These are single-seed gate results. The fusion study has a different sampling and repeat protocol.

## Inspect outputs

| Output | What it contains |
| --- | --- |
| `runs/gate/{protocol,scales,manifest}.json` | Exact scene/view lists, calibration constants and run provenance |
| `runs/gate/zero_check.json` | Per-image λ = 0 equality checks |
| `runs/gate/{validation_metrics,selection}.json` | Seven validation settings and the locked positive candidate |
| `runs/gate/{test_metrics,benchmark}.json` | Test metrics, paired intervals and three-image runtime comparisons |
| `runs/gate/figures/` | Validation mask and ranked official-test failure crop |

See the [validation example from slide 5](../docs/figures/reliability-map.png) for the saved wet photo and filtering mask. The core scoring and figures run here without the old partner handoff folder. The modified upstream source is covered by the [DiffUR³ GPL v3 license](LICENSE.diffur3).
