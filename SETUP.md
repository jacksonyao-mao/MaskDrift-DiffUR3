# Set up the full RDRF experiments

Run commands from the project root. The full runs use an NVIDIA GPU and enough disk for both RDRF splits, four upstream checkpoints, and experiment caches. The historical runs used a TITAN RTX with 24 GB of memory. The small [cached example](demo.py) needs only NumPy, Pillow and OpenCV.

## 1. Create the environment

```sh
conda env create -f environment.yaml
conda activate maskdrift
python -c "import cv2, torch, torchvision; print(torch.__version__, torchvision.__version__, cv2.__version__, torch.cuda.is_available())"
```

Expect PyTorch 2.4.1, torchvision 0.19.1, OpenCV 4.11 and `True` for GPU work. The environment selects the CUDA 11.8 build of PyTorch. Use a compatible NVIDIA driver. Lightning and torchmetrics are pinned because the released Stable Diffusion checkpoint contains legacy Python objects. The old environment contained both OpenCV distributions. This environment installs the headless distribution once to provide `cv2` and SIFT.

This shared environment follows Sihan's CUDA 11.8 runs. Hanyang's original setup used Python 3.11, PyTorch 2.4.1 with CUDA 12.1, and SciPy 1.15.3. Keep the attention backend, seeds and dependency versions with any measurements you report. A numerical rerun in the shared environment can differ from the historical one.

## 2. Get DiffUR³

```sh
git clone https://github.com/XingyuLiu00/DiffUR3.git external/DiffUR3
git -C external/DiffUR3 checkout ea1696bdceb6362d0d29d23f38516c7971f934d8
```

This is the [upstream revision](https://github.com/XingyuLiu00/DiffUR3/tree/ea1696bdceb6362d0d29d23f38516c7971f934d8) recorded in the project's archived pilot cache. The unmodified upstream code provides Stage I and Stage II for the baseline, fusion and student experiments.

For Hanyang's experiment, follow the [gate setup and run instructions](gate/README.md). They prepare a second checkout with the group's gate patch and leave this baseline unchanged.

## 3. Download the weights and paired images

```sh
python scripts/prepare_assets.py --weights --data training testing
```

Alternatively download the [released weights](https://github.com/XingyuLiu00/DiffUR3#-pre-trained-models) and [RDRF data](https://github.com/hezw2016/RDRF-dataset#download) yourself. The dataset authors provide Google Drive and Baidu links. The expected layout is

```text
weights/
  stage1.pth
  stage2.pt
  fidelity_encoder.pt
  v2-1_512-ema-pruned.ckpt
data/
  RDRF-training/{LQ,GT}/
  RDRF-testing/{LQ,GT}/
```

The input folder may also be named `input`. An input such as `001-002.png` is paired with the scene reference `001.png`. The script reuses existing weights and splits, and keeps downloaded ZIPs under `data/downloads/`. LPIPS downloads pretrained AlexNet weights on first use. The feature and drifting losses use pretrained VGG16 weights from torchvision. For an offline experiment, populate the PyTorch weights cache for both models beforehand.

## 4. Rebuild the original splits

```sh
python -m fusion prepare --data data --split development --out runs/manifests/development.json
python -m fusion prepare --data data --split official_test --out runs/manifests/test.json
```

These commands pair the archived filenames with the images on your machine. Expect 1,536 training views from 192 scenes, 72 validation views from 24 scenes, and 277 official test views from 91 scenes for the fusion/student study. Select checkpoints and blend settings on development data. Use the official test set only for the frozen comparison.

## 5. Run and check an experiment

Start with [one cached photo](examples/README.md) or follow the [fusion and student guide](fusion/README.md) for a full run. The guide lists each method name, input folder and expected output. From the repository root, run the local checks with

```sh
python -m unittest discover -s tests -v
python scripts/check_gate_validation.py
```

The first command exercises the implementation on small fixtures. The second checks the archived mask table against the presentation's selection rule. To check a new table, pass its CSV path. Compare full experiment outputs with the [published reference tables](docs/results/README.md).
