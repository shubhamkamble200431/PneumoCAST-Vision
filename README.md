# PneumoCAST-Vision

Deep-learning pneumothorax segmentation on chest radiographs (SIIM-ACR): seven
reference baseline architectures, **PneumoCAST** (the full research model) and
**PneumoCAST-Lite** (its lightweight parameter-reduced variant), plus a local
web app for interactive inference. This single README covers everything
except the web app, which has its own [website/README.md](website/README.md).

> Research code, not a medical device. Checkpoints are shipped via Git LFS
> (see **Cloning** below) -- a plain `git clone` without LFS will leave you
> with small pointer files instead of real weights.

## Repository layout

```text
PneumoCAST-Vision/
├── README.md                    # this file
├── requirements.txt              # training/evaluation dependencies
├── baseline_models/              # the 7 original reference architectures
│   ├── models/                   # architecture code (one file per family)
│   ├── data.py, metrics.py, engine.py   # shared preprocessing/postprocessing/train loop
│   ├── train/                    # training entrypoints + configs
│   │   ├── experiment.yaml           # one config, all 7 models' hyperparameters
│   │   ├── prepare_data.py           # build the resized image/mask cache
│   │   ├── run_one.py                # train + evaluate one (model, seed)
│   │   ├── launch_all.py             # multi-GPU scheduler for all (model, seed) jobs
│   │   └── aggregate.py              # collect runs/*/seed_*/metrics.json into summaries
│   └── checkpoints/               # one best-seed checkpoint per model (see table below)
├── pneumocast/                   # PneumoCAST (full model)
│   ├── ptxseg/                    # architecture, preprocessing, postprocessing
│   ├── train.py, run_all_seeds.py, predict.py, evaluate.py, prepare_data.py
│   ├── config.yaml                # main training configuration
│   └── checkpoints/best.pt        # best-seed (2026) checkpoint + results.json
├── pneumocast_lite/               # PneumoCAST-Lite (lightweight variant)
│   ├── ptxseg/                    # same architecture family, config-driven
│   ├── train.py, run_all_seeds.py, predict.py, evaluate.py, prepare_data.py
│   ├── config.yaml                # main (full Lite) training configuration
│   ├── ablation_configs/          # 6 parameter-reduction ablation configs
│   └── checkpoints/best.pt        # best-seed (42) checkpoint + results.json
└── website/                       # local web app for interactive inference
    └── README.md                  # separate install/launch instructions
```

## Requirements

- Python 3.10+ (3.12 recommended for the website; training code works on 3.10+).
- PyTorch + torchvision matching your CUDA version -- install this **first** from
  [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).
- Then:

```bash
pip install -r requirements.txt
```

This covers `baseline_models/`, `pneumocast/` and `pneumocast_lite/`. The
`website/` app has its own, separate `website/requirements.txt`.

## Cloning (Git LFS)

The checkpoints in this repo (`*.pt`, `*.pth`) are tracked with
[Git LFS](https://git-lfs.com/). Install it once, then clone normally:

```bash
git lfs install
git clone https://github.com/shubhamkamble200431/PneumoCAST-Vision.git
cd PneumoCAST-Vision
```

If you already cloned without LFS installed, run `git lfs pull` afterwards
inside the repo to fetch the real checkpoint contents.

## Getting the data

This project trains and evaluates on the **SIIM-ACR Pneumothorax
Segmentation** dataset. The official download tooling and instructions are at
the SIIM-ACR GitHub organization:

- https://github.com/SIIM-ACR/SIIM-ACR-Pneumothorax-Segmentation

Follow that repository's instructions to obtain the raw images/masks (PNG or
DICOM layout), then lay them out under a local `data/raw/` folder (per
model-family instructions below) and run the matching `prepare_data.py` to
build the resized train/val/test cache every training script expects.

## baseline_models/ -- the 7 reference architectures

MAnet (ResNet-34), U-Net (ResNet-50), U-Net (EfficientNet-B4), U-Net
(ResNet-34), U-Net++ (ResNet-34), PTXSeg-Net (reimplementation), U-Net
(EfficientNet-B0).

```bash
cd baseline_models
python train/prepare_data.py /path/to/raw_data         # build data/cache/
python train/run_one.py unet_effnetb4 42               # train+evaluate one (model, seed)
python train/launch_all.py --gpus 0,1                  # or: schedule all 7 models x 3 seeds
python train/aggregate.py                              # collect runs/*/seed_*/metrics.json
```

Architecture dispatch lives in `models/__init__.py` (`build_model(name)`);
preprocessing/postprocessing are in `data.py` / `metrics.py`; the shared
train/eval loop is in `engine.py`. Hyperparameters for all 7 models live in
one place: `train/experiment.yaml`.

### Included checkpoints (best of 3 seeds, by validation-tuned test Dice)

| Model | Seed | Test Dice |
|---|---:|---:|
| PTXSeg-Net (reimplementation) | 44 | 0.8279 |
| U-Net (ResNet-50) | 43 | 0.8454 |
| U-Net (EfficientNet-B4) | 43 | 0.8566 |
| U-Net (ResNet-34) | 43 | 0.8201 |
| U-Net++ (ResNet-34) | 43 | 0.8242 |
| MAnet (ResNet-34) | 43 | 0.8034 |
| U-Net (EfficientNet-B0) | 43 | 0.8435 |

Each `baseline_models/checkpoints/<model>/metrics.json` carries the
validation-tuned postprocessing (`tuned_threshold`, `tuned_min_area_512`)
needed to reproduce the reported test metrics at inference time.

## pneumocast/ -- PneumoCAST (full model)

SE-ResNeXt50 encoder, global-context transformer (GCT), attention-gated
decoder with deep supervision, classification-gate head, boundary head and
multi-view input encoding.

```bash
cd pneumocast
python prepare_data.py /path/to/raw_data
python train.py --config config.yaml --seed 42
python run_all_seeds.py --config config.yaml --seeds 42 123 2026
python evaluate.py --runs runs/pneumocast/seed_42
python predict.py --runs runs/pneumocast/seed_2026 --input some_folder --out predictions/
```

Included checkpoint: best of 3 seeds (42/123/2026) by test image-wise Dice --
**seed 2026, Dice 0.8623** (`pneumocast/checkpoints/best.pt` +
`results.json`, which carries the tuned post-processing operating point).

### Component ablations

The 6 component ablations are the same architecture/training code with one
flag flipped (no separate config files needed) -- run any of these in place
of the default `config.yaml` command above:

| Ablation | Override flag |
|---|---|
| w/o boundary head | `--set model.use_boundary=false` |
| w/o GCT | `--set model.use_gct=false` |
| w/o multi-view input | `--set model.multi_view=false` |
| w/o classification-gate head | `--set model.use_cls_head=false` |
| w/o attention gates | `--set model.use_attention=false` |
| w/o deep supervision | `--set model.deep_supervision=false` |

(`train.py --config config.yaml --seed 42 --set model.use_gct=false`, etc.
`--set` applies `section.key=value` overrides on top of `config.yaml` via
`ptxseg.utils.apply_overrides`.)

## pneumocast_lite/ -- PneumoCAST-Lite (lightweight variant)

Same architecture family as PneumoCAST, config-driven, with a lighter
EfficientNet-B4 encoder and a smaller decoder as the baseline parameter cut.

```bash
cd pneumocast_lite
python prepare_data.py /path/to/raw_data
python train.py --config config.yaml --seed 42
python run_all_seeds.py --config config.yaml --seeds 42 123 2026
```

Included checkpoint: best of 3 seeds by test image-wise Dice -- **seed 42,
Dice 0.8588** (`pneumocast_lite/checkpoints/best.pt` + `results.json`).

### Parameter-reduction ablations

Further reductions beyond the PneumoCAST-Lite baseline, each its own config
under `ablation_configs/` (run with `python train.py --config
ablation_configs/<name>.yaml --seed <seed>`):

| Ablation | What changes |
|---|---|
| `no_multiview.yaml` | multi-view input disabled |
| `decoder192.yaml` | decoder channels reduced to [192, 96, 48, 24, 12] |
| `decoder128.yaml` | decoder channels reduced to [128, 64, 32, 16, 8] |
| `effnetv2rwt.yaml` | encoder swapped to EfficientNetV2-RW-T |
| `effnetb2.yaml` | encoder swapped to EfficientNet-B2 |
| `effnetb0.yaml` | encoder swapped to EfficientNet-B0 |

## website/

A local FastAPI/Uvicorn app (radiograph review, batch ZIP analysis, research
benchmarks) that loads these same checkpoints for interactive inference. It
is self-contained under `website/` with its own dependencies and its own
clone/install/launch instructions -- see **[website/README.md](website/README.md)**.

## License and attribution

No license is assumed by this repository; add one before any public
redistribution. The `website/` app retains attribution to its original
source application; see `website/README.md`'s own notes.
