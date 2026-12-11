# One real crop to try

`057-001/` contains four aligned 192 × 192 RGB crops from RDRF photo 057-001. They come from the team's `fusion_pilot_v1_review.zip`, directory `examples/057-001/`. The crop starts at pixel (420, 260) in each original 1080 × 720 file, measured from the top left.

| File | What it contains |
| --- | --- |
| `wet.png` | Camera input |
| `stage1.png` | Archived Stage I prediction |
| `diffur3_50.png` | Archived 50-step Stage II prediction |
| `gt.png` | Paired clean reference, used for scoring only |

Run `python demo.py` from the repository root. The demo computes fixed two-band fusion and reports RGB mean absolute error for this crop. The Gaussian filter has a 24-pixel radius, so applying it to the crop changes the context at its borders. For the paper's metrics, run inference and evaluation on full images. The [RDRF release](https://github.com/hezw2016/RDRF-dataset) provides the full dataset and its usage terms.
