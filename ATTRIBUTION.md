# Code, data and results

| Source | Role in this repository |
| --- | --- |
| [Liu et al., *Unified Removal of Raindrops and Reflections*](https://xingyuliu00.github.io/diffur3/) and the [official DiffUR³ code and checkpoints](https://github.com/XingyuLiu00/DiffUR3) | Published two-stage baseline, pretrained weights, inference components and luminance evaluation. See [setup](SETUP.md) for the revision used by the team. |
| [Deng et al., *Generative Modeling via Drifting*](https://arxiv.org/abs/2602.04770) | Sihan adapted the attraction–repulsion training objective to frozen VGG16 features of the student prediction and its paired clean reference. The fixed 10-step teacher supplies an additional RGB loss in the teacher-trained variants. |
| [RDRF dataset](https://github.com/hezw2016/RDRF-dataset) | Paired wet-glass and clean photographs. The small [example](examples/README.md) and [figure gallery](docs/figures/README.md) document the image IDs and crops used here. Obtain the full dataset from the authors and follow their usage terms. |
| Hanyang Wang | Reliability-mask guidance inside Stage II, the comparison of mask estimators and strengths, and diagnostics in reliable regions. |
| Sihan Yao | Image-space fixed and learned frequency fusion, teacher and clean-target student experiments, and the corresponding restoration comparisons. |
| Sihan Yao and Hanyang Wang, *Restoring images through wet glass*, COMPSCI 302, December 2026 | Source for the [reported results](docs/results/README.md) and the presentation examples. |

Checkpoints, full-resolution dataset releases and the upstream model code retain their authors' terms. Large weights and full datasets are downloaded separately.

The [gate patch](gate/diffur3.patch) modifies upstream DiffUR³ sources. The original repository supplies the [GNU GPL v3 license](gate/LICENSE.diffur3) for those sources. Hanyang's original experiment and patch are preserved at commit `50e4bda`. The integrated commands retain the two estimators and gate behavior, use shared data and weight paths, and correct the loading of 16-bit grayscale PNG masks across Pillow versions.
