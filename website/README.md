# PneumoVision

**Deep Learning–Based Pneumothorax Segmentation and Comparative Evaluation**

PneumoVision is a locally executed research application accompanying a pneumothorax segmentation study. It integrates nine selected trained checkpoints in three workspaces: single-image radiograph review, ZIP-based batch analysis, and comparative research benchmarking. No cloud hosting, account, API key or retraining is required to run it after installing the software and model weights.

> **Research use only.** This prototype is not a clinically validated diagnostic or treatment system. An empty prediction does not exclude pneumothorax. Use only authorized, de-identified research images. Do not use the application for patient management.

## Overview and features

- **Radiograph review:** upload an 8-bit PNG/JPEG chest radiograph, select a model, view the predicted region, adjust overlay opacity, inspect the binary mask, and export the overlay or mask.
- **Batch analysis:** upload a ZIP of up to 100 de-identified PNG/JPEG radiographs, select one model, and download per-image masks, overlays and a CSV report. Invalid images are reported individually.
- **Experimental area measurements:** image-area percentage and the original approximate severity percentage (predicted lesion pixels divided by 40% of total image pixels, multiplied by 100). The denominator is assumed, not measured lung area. It is not a validated severity score, hemithorax ratio, volume, or treatment recommendation. The separate lung segmentation model needed for true lung-wise ratios is not included.
- **Research benchmarks:** mean/P95 latency, serial throughput, sampled peak RAM, checkpoint size, parameter count and estimated supported-operator GFLOPs; optional NVIDIA GPU power, energy and allocated VRAM. CSV and JSON exports.
- **Reported segmentation metrics:** supplied historical test Dice, positive-case Dice, IoU, pixel and case sensitivity, case specificity, case F1, and an exploratory accuracy–latency plot. These are not fresh validation of uploaded images. PneumoCAST-Lite includes explicitly marked three-seed manuscript means and seed-specific detection metrics.

## Quick start

### Prerequisites

- Git, Python **3.12** (64-bit recommended), and an internet connection for installation and checkpoint download.
- CPU execution is supported; compatible NVIDIA GPU and CUDA-enabled PyTorch are optional. An SSD and at least 8 GB RAM are recommended; 16 GB is preferable. Allow several GB of free disk space for Python packages and the approximately 1 GB of trained weights. These are practical recommendations, not measured minimum requirements.
- Windows and Linux commands are shown below; macOS CPU installation may work but is not independently verified.

### 1. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/shubhamkamble200431/PneumoCAST-Vision.git
cd PneumoCAST-Vision/website
```

### 2. Create an environment and install dependencies

**Windows PowerShell** (no activation required):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux:**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

On macOS use `python3.12 -m venv .venv` and `.venv/bin/python -m pip install torch torchvision` without the CPU-wheel index, followed by the requirements file. To use NVIDIA CUDA, select the matching torch/torchvision installation at [PyTorch's official installer](https://pytorch.org/get-started/locally/) instead of the CPU-wheel command. Do not mix incompatible torch and torchvision builds.

The remaining examples use Windows PowerShell; on Linux/macOS replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

### 3. Download and install the trained weights

The repository contains source, model definitions, the exact checkpoint manifest, and available evaluation metadata. The large weights are distributed separately using the GitHub Release asset **`pneumovision-weights-v1.0.0.zip`**, under tag **`v1.0.0`**. See [Releases](https://github.com/shubhamkamble200431/PneumoCAST-Vision/releases) (if the maintainer has published one). This avoids GitHub's normal 100 MiB per-file limit.

```powershell
.\.venv\Scripts\python.exe manage_weights.py download
```

This command reads your GitHub clone's origin, downloads the release asset, installs all nine checkpoints in the expected directories, verifies each SHA-256 hash and installs matching threshold metadata. It does not train models. The download is roughly 1 GB. Existing matching weights are retained.

If you downloaded the release asset in a browser instead, run:

```powershell
.\.venv\Scripts\python.exe manage_weights.py install "$HOME\Downloads\pneumovision-weights-v1.0.0.zip"
```

If using a source ZIP rather than a Git clone, use `manage_weights.py download --repo shubhamkamble200431/PneumoCAST-Vision`. Alternatively (and simplest for this repo): the checkpoints are already included directly under `../baseline_models/*/checkpoints/`, `../pneumocast/checkpoints/` and `../pneumocast_lite/checkpoints/` at the repo root -- run `install_selected_models.py --source ../` to copy them into `models/` without needing any GitHub Release at all.

### 4. Verify the installation

```powershell
.\.venv\Scripts\python.exe verify_models.py --model all
```

This loads each checkpoint strictly and tests a forward pass using an artificial gradient. It tests software functionality, not clinical accuracy. You can check a single model first using `--model ptxsegnet_original`. Expect `9/9 inference smoke tests passed` only if every model succeeds. Check the terminal traceback if any fails.

### 5. Launch PneumoVision

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser. To stop the server, press `Ctrl+C`. The app is intentionally bound to localhost; do not expose the research API directly to the internet. If port 8000 is already in use, stop the old application or use port 8001.

## Using PneumoVision

| Workspace | Purpose | Outputs |
|---|---|---|
| **Radiograph review** | Analyze one chest radiograph using a selected model. | Original image, predicted overlay, binary mask and experimental area estimates. |
| **Batch analysis** | Analyze multiple radiographs from a ZIP using one selected model. | Downloadable ZIP with per-image masks, overlays and a CSV report. |
| **Research benchmarks** | Compare model efficiency on a common input and inspect historical test results. | Computational and segmentation metric tables, matched accuracy–latency plot, CSV and JSON exports. |

### 1. Radiograph review

1. Select **Radiograph review** and attach an authorized, de-identified 8-bit PNG or JPEG chest X-ray (up to 10 MiB).
2. Choose an installed model and click **Analyze image**.
3. Inspect the original image and predicted region. Adjust the overlay opacity or switch to the binary mask.
4. Download the mask or composite overlay if needed.

The predicted image-area percentage is the fraction of mask pixels classified as lesion, multiplied by 100. The experimental severity estimate uses the original heuristic:

```text
Experimental severity (%) = 100 × predicted lesion pixels / (0.4 × total mask pixels)
```

The denominator is an assumed area, not a measured lung mask. The separate Phase I lung model is not included. This value is not a validated clinical severity score, a volume measurement or a basis for treatment. An empty predicted mask does not rule out pneumothorax.

### 2. Batch analysis

1. Create a ZIP archive containing de-identified PNG/JPEG radiographs. Nested folders are supported.
2. Select **Batch analysis**, attach the archive and choose one installed model.
3. Click **Analyze ZIP** and keep the local server and browser tab running until the request completes. Images are processed sequentially using the same inference pipeline as radiograph review (batch size 1).
4. Click **Download results ZIP** to save the generated archive. The page displays final aggregate counts; it does not currently show a live per-image percentage or ETA.

The output archive contains:

```text
pneumovision-batch-results.zip
├── results.csv       # Per-image findings, area estimates, latency and status
├── README.txt        # Interpretation and methodology notes
├── masks/            # Binary PNG masks at original image dimensions
└── overlays/         # Composite PNG overlays at 55% opacity
```

`results.csv` includes source filename, model, predicted lesion presence, predicted image-area percentage, experimental severity percentage, lung-wise ratios if available, adapter inference latency, output paths and errors. Duplicate filenames are disambiguated; non-image files are ignored and unreadable images are recorded as failed without discarding successful results.

| Batch limit | Maximum |
|---|---:|
| Image members | 100 |
| Total archive entries | 500 |
| Compressed upload | 100 MiB |
| Total uncompressed input | 200 MiB |
| Individual image | 10 MiB |
| Image pixel budget | 4096 × 4096 pixels total |
| Generated image output | 512 MiB |

Split larger requests into smaller archives. Inference is local, and archive paths are not extracted to disk. The result archive is normally deleted from temporary server storage after transmission. The browser retains its latest result until replaced or closed. Output files can contain input filenames and image pixels; handle them as research data. See `batch_analysis.py` for the exact API behavior and limits (the request/response contract described above is authoritative).

### 3. Research benchmarks

Choose a representative de-identified image, select one or more models, set warm-up and measured runs, and click **Run comparison**. Warm-up runs prepare the model and are excluded from measured latency. No model training takes place. The historical accuracy table is available without running a benchmark. See the benchmark methodology below.

## Supported models

One selected checkpoint per architecture; the actual training seed differs across models.

| Model | Seed | Input | Operating point |
|---|---:|---:|---|
| PneumoCAST-Lite (EfficientNetV2 RW-T) | 2026 | 512 × 512 | Default, tuned results not supplied |
| PneumoCAST | 2026 | 512 × 512 | Supplied validation-tuned |
| Original PTXSeg-Net | 44 | 512 × 512 | Supplied validation-tuned |
| U-Net ResNet-50 | 43 | 512 × 512 | Supplied validation-tuned |
| U-Net EfficientNet-B4 | 43 | 512 × 512 | Supplied validation-tuned |
| U-Net ResNet-34 | 43 | 256 × 256 | Supplied validation-tuned |
| U-Net++ ResNet-34 | 43 | 256 × 256 | Supplied validation-tuned |
| MA-Net ResNet-34 | 43 | 256 × 256 | Supplied validation-tuned |
| U-Net EfficientNet-B0 | 43 | 512 × 512 | Supplied validation-tuned |

The UI retains its existing model names (PneumoCAST / PneumoCAST-Lite).

The exact filenames and SHA-256 hashes are in `selected_models.json`. Model architectures, inference preprocessing and threshold logic are retained from the integrated reference code. Input resolutions and TTA differ by architecture. The local severity proxy preserves the original area formula but does not include the unused clinical classification/treatment-generation routines.

## Reproducing efficiency benchmarks

1. Open **Research benchmarks** and select a de-identified test image.
2. For a quick software check, select one model, use 1 warm-up and 5 measured runs. For research experiments, start with 20 warm-ups and 100 measured runs per model.
3. Select the models, run the comparison, then export efficiency CSV, accuracy CSV and detailed JSON.
4. Repeat across representative images and independent sessions. Use identical hardware, batch size, thread settings, and measurement protocol. Preserve the exported environment and raw timing samples. The actual runtime includes model loading, process startup, warm-up and a separate FLOP profiling pass.

| Metric | Definition / limitation |
|---|---|
| Mean and P95 latency (ms/image) | Synchronized batch-1 adapter timings, including preprocessing, forward/TTA and postprocessing; excludes decoding, loading, browser rendering and area measurement. P95 is NumPy's linear percentile. |
| Throughput (images/s) | 1000 divided by mean latency in ms; sequential batch-1, not maximum batched throughput. |
| Peak RAM (MB) | Sampled process RSS in a fresh worker, including loaded model and runtime, sampled every 10 ms during measured loop. Transient peaks may be missed; not whole-system RAM. |
| Model size (MB) | Actual checkpoint file bytes / 1e6. |
| Parameters (millions) | All model parameters / 1e6. |
| Estimated GFLOPs/image | Separate PyTorch FlopCounterMode pass including TTA. Supported operations only; multiply-add counted as two where registered. Not a full exact count; missing/unsupported operations can affect comparisons. |
| Optional GPU metrics | NVIDIA NVML board-level power/energy and PyTorch peak allocated GPU memory, when available. CPU mode reports N/A, not zero. |

## Reported segmentation performance

The existing nine-model table displays historical test results, not accuracy calculated from uploaded radiographs. Ground-truth masks are not supplied by the upload workflow. The table and accuracy CSV report overall image-wise Dice, positive-only Dice, image-wise IoU, pixel sensitivity, case sensitivity, specificity and case F1.

For the eight other models, results come from the supplied individual selected-checkpoint test metadata in `supplied_metadata/`. PneumoCAST pixel sensitivity remains unavailable.

**PneumoCAST-Lite (EfficientNetV2-RW-T), seed 2026:** the manuscript reports overlap and pixel recall as three-seed means (Tables 5 and 8), and per-seed confusion counts in Table 10. The standard table uses the following values unless matching individual-run test metadata are supplied:

| Metric | Reported value | Basis |
|---|---:|---|
| Overall Dice | 0.8593* | Three-seed mean |
| Positive-only Dice | 0.4148* | Three-seed mean |
| IoU | 0.8419* | Three-seed mean |
| Pixel sensitivity | 0.5649* | Three-seed mean |
| Case sensitivity | 0.5724 | Seed 2026 |
| Specificity | 0.9824 | Seed 2026 |
| Case F1 | 0.6989 | Seed 2026 |

\* Asterisks identify manuscript test means across seeds 42, 123 and 2026; they are not individual seed-2026 scores. The case metrics are calculated from Table 10 (TP = 166, FN = 124, FP = 19, TN = 1063; 1,372 test images). Source: accompanying manuscript, Tables 5 (p. 22), 8 (p. 31) and 10 (p. 36). The reported PneumoCAST-Lite test evaluation used validation-tuned settings, while the deployed PneumoCAST-Lite currently uses default thresholds. The mixed-basis PneumoCAST-Lite row must not be interpreted as a single-checkpoint accuracy result.

The accuracy–latency plot uses only matching checkpoint hashes and result sidecars verified against the manifest; PneumoCAST-Lite is currently excluded. Latency and historical accuracy come from different experiments. Differences in evaluation protocol, precision and rounding can affect comparability.

## Troubleshooting

- **Unavailable models:** run the weight downloader/installer and `verify_models.py`. A successful SHA-256 check is not an inference test.
- **404 on weights:** ensure the maintainer published the public `v1.0.0` release and named the asset exactly as documented. Private repositories/releases require authorized manual downloads.
- **CUDA unavailable:** use CPU. Check `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` in your environment. Set `$env:PTX_DEVICE='cpu'` in PowerShell or `export PTX_DEVICE=cpu` in Bash before launch to force CPU.
- **Strict state-dict mismatch:** check exact checkpoint and package versions, especially timm and segmentation-models-pytorch. Do not bypass strict loading. The dependency ranges are not a fully validated lockfile; record working versions with `python -m pip freeze` for reproducibility.
- **Page not loading or `Failed to fetch`:** ensure Uvicorn is still running in the terminal, check the address/port, and hard-refresh (`Ctrl+F5`). If the server stopped, inspect the Python terminal for the underlying error.
- **Batch ZIP rejected:** check the archive limits, supported image formats and individual image size. Split large archives into smaller ones. Per-image failures are listed in `results.csv`.
- **Image upload rejected:** only 8-bit PNG/JPEG up to 10 MB and 4096×4096 total pixel budget are accepted. DICOM is not supported directly. Use a separately verified conversion process.
- **RAM/FLOPs or GPU telemetry N/A:** see benchmark notes; some operators or hardware may not support measurement.

## Project layout

```text
website/
├── README.md                  # this file: installation and usage guide
├── app.py                     # FastAPI routes and local web server
├── batch_analysis.py          # ZIP processing and result generation
├── model_registry.py          # model loader/device selection
├── models.json                # nine model specifications
├── selected_models.json       # checkpoint identities and SHA-256 hashes
├── manage_weights.py          # release build/download/install
├── install_selected_models.py # import original author-supplied weights
├── verify_models.py           # inference smoke tests
├── adapters/                  # reference architectures and inference logic
├── supplied_metadata/         # reported test results and configuration
├── static/                    # browser interface
├── benchmark_worker.py        # isolated benchmark process
├── benchmark_metrics.py       # RAM/FLOP profiling
├── power_monitor.py           # optional NVIDIA telemetry
├── reported_accuracy.py       # historical accuracy and checkpoint matching
├── tests/                     # synthetic API and batch tests
└── models/                    # installed weights, excluded from Git
```

## Testing

For synthetic API integration tests, install `pytest` and `httpx` in your virtual environment, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pytest tests/test_app.py tests/test_batch.py
```

The checkpoint verification script in Quick start tests all nine model forward passes; synthetic API tests check software behavior. Neither establishes clinical validity.

## Publication and attribution

Companion research application for the manuscript *PneumoCAST: Pneumothorax Contour-Aware Segmentation Transformer for Lightweight Segmentation of Chest Radiographs*. Final bibliographic information, author order and DOI should be confirmed by the research team before adding a formal citation. The maintainers must confirm all source and checkpoint redistribution rights and choose a license before making the repository public. No license or authorship is assumed by this package. Release-cutting instructions (if you choose to publish a weights Release) live in the docstring at the top of `manage_weights.py`.
