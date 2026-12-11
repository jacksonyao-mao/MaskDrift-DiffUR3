# Figure sources

`architecture.tex` is the TikZ source for the pipeline in the project README. Its frozen backbone follows slide 3 of Sihan Yao and Hanyang Wang's *Restoring images through wet glass* (CS302, December 7, 2026), based on Figure 4(a) of Liu et al., *DiffUR³*. The mask feeds the Stage II gate. The solid paths carry the restoration inputs, and the dashed paths show supervision of the one-pass student. Fusion experiments use the original gate at λ = 0. The learned branch shows the two-map variant.

The wet, Stage I and clean thumbnails come from the bundled crop 057-001. The two grayscale insets show the broad and detail components of the 50-step diffusion correction on that crop. The broad component uses the fixed blend's 49 × 49 Gaussian with σ = 8 pixels. Subtracting it from the correction gives the detail component. Both insets display luminance on the same scale, with zero at gray level 128 and a gain of six for visibility.

To rebuild the drawing from this directory with Tectonic and Poppler, run

```sh
tectonic architecture.tex
pdftoppm -r 220 -png -singlefile architecture.pdf architecture
```

The three test-set strips preserve the 256 × 256 crops in their sources. The validation pair shows the full images reduced to fit. Labels and borders were added for readability.

| Figure | RDRF case | Source and selection |
|---|---|---|
| [Filtering reliability map](reliability-map.png) | 008-029 (validation) | Wet input and filtering estimate from slide 5. Brighter pixels assign more weight to wet-input features. |
| [Learned fusion](learned-fusion.png) | 091-005 | Group evaluation archive, `test/metrics/crops/two_map_residual_vs_diffur3_50_median_091-005.png`. Selected as the median image by mean Sobel gain of two-map fusion with a residual over DiffUR³-50. The displayed replicate is T302_D231. |
| [Fixed fusion and student](fusion-student.png) | 015-001 | Four panels from presentation slide 8 (group report, Figure 2). The evaluation's crop-selection file identifies this case as a student loss relative to fixed fusion-10 on the Sobel measure. |
| [Reliability mask](mask-guidance.png) | 042-007 | Three panels from presentation slide 6, using diffusion seed 231. This is a failure example selected for the largest increase in whole-image edge error under mask guidance. |

The median example illustrates a typical comparison on one metric. The two failure examples show where methods disagree. See the test-set averages in the main README for overall performance.
