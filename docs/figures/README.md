# Figure sources

[Architecture (PDF)](architecture.pdf) is an editable [TikZ drawing](architecture.tex) with a [PNG preview](architecture.png). Its backbone follows slide 3 of Sihan Yao and Hanyang Wang's *Restoring images through wet glass* (CS302, December 7, 2026), based on Figure 4(a) of Liu et al., *DiffUR³*. The dotted training connection and fusion equations show how the two-band teacher fits into Sihan's experiments. The fixed blend uses a 49 × 49 Gaussian at σ = 8 pixels. Learned spatial weights lie between zero and one. The student takes only the wet photo and Stage I image at inference.

To rebuild the drawing from this directory with Tectonic and Poppler, run

```sh
tectonic architecture.tex
pdftoppm -r 180 -png -singlefile architecture.pdf architecture
```

The three test-set strips preserve the 256 × 256 crops in their sources. The validation pair shows the full images reduced to fit. Labels and borders were added for readability.

| Figure | RDRF case | Source and selection |
|---|---|---|
| [Filtering reliability map](reliability-map.png) | 008-029 (validation) | Wet input and filtering estimate from slide 5. Brighter pixels assign more weight to wet-input features. |
| [Learned fusion](learned-fusion.png) | 091-005 | Group evaluation archive, `test/metrics/crops/two_map_residual_vs_diffur3_50_median_091-005.png`. Selected as the median image by mean Sobel gain of two-map fusion with a residual over DiffUR³-50. The displayed replicate is T302_D231. |
| [Fixed fusion and student](fusion-student.png) | 015-001 | Four panels from presentation slide 8 (group report, Figure 2). The evaluation's crop-selection file identifies this case as a student loss relative to fixed fusion-10 on the Sobel measure. |
| [Reliability mask](mask-guidance.png) | 042-007 | Three panels from presentation slide 6, using diffusion seed 231. This is a failure example selected for the largest increase in whole-image edge error under mask guidance. |

The median example illustrates a typical comparison on one metric. The two failure examples show where methods disagree. See the test-set averages in the main README for overall performance.
