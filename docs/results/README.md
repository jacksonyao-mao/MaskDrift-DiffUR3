# Results shown in the presentation

The CSVs preserve the rounded values in the group's December 7, 2026 presentation. They are reference values for comparing a new run. A command completing successfully does not establish numerical reproduction.

An independent check recomputed the five metrics for each of the 20 main test methods from 49,860 archived per-image rows. All 100 values matched slide 9 at the printed precision. The two one-step rows belong to the separate follow-up.

The release scorer was also compared with the historical implementation on a native 256 × 256 crop from official-test photo 091-005. Y-PSNR, Y-SSIM, pretrained AlexNet LPIPS, Sobel and SIFT agreed within 1e-12. Small training checks exercised all 11 model variants through an optimizer update and checkpoint reload. They used synthetic inputs and random feature weights for the feature-loss smoke checks. Training the full set of models and regenerating all 277 predictions is a separate experiment.

| File | Population | How to interpret it |
| --- | --- | --- |
| [Gate validation](gate-validation.csv) | 24 validation scenes | Compare each mask and strength with the original gate at λ = 0. A passing run may lose at most 0.05 dB Y-PSNR and increase LPIPS by at most 0.002. All six positive-strength settings failed. |
| [Official test](official-test.csv) | 277 RDRF test photos in 91 scenes | Y-PSNR, Y-SSIM and LPIPS are image means. Sobel error (reported ×1,000) and SIFT coverage (%) are scene means. Blank cells indicate unavailable measurements. |

Rows marked `*` came from a separate one-step sampler study. Its Stage I LPIPS reference was 0.09465, compared with 0.09246 in the main run. The cause is unresolved. Compare LPIPS within the same scoring run. One-step sampling truncates the diffusion sampler and is a separate experiment from training a student.

Slide 9 reports 79.82 s per photo for DiffUR³-50, 19.64 s for fixed fusion-10 and 0.365 s for a student on a TITAN RTX. The one-step follow-up reports 5.991 s per photo for fixed fusion-1 and compares this with the 0.365 s student timing. Timed outputs were not certified pixel-identical to the scored outputs. These historical figures describe the original setup.

For the mask study, the fidelity decision favors λ = 0. Filtering at λ = 0.5 was separately evaluated on the official test as the least damaging positive candidate. Mask validation uses one view per held-out scene and the test uses diffusion seed 231. The fusion study validates on three views from each development scene and tests diffusion seeds 231, 232 and 233. Interpret comparisons within the stated protocol.
