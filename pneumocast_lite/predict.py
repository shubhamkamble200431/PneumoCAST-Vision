"""Run trained PneumoCAST-Lite model(s) on new chest X-rays (DICOM, PNG or JPG).

  # one model
  python predict.py --runs runs/pneumocast_lite/seed_42 --input data/raw/stage_2_images --out predictions/seed42
  # the 3-seed ensemble (thresholds taken from the ensemble evaluation)
  python predict.py --runs runs/pneumocast_lite/seed_42 runs/pneumocast_lite/seed_123 runs/pneumocast_lite/seed_2026 ^
                    --params runs/pneumocast_lite/ensemble/results.json --input some_folder --out predictions/ensemble

Outputs: overlays/*.png, masks/*.png (original resolution), predictions.csv
and submission.csv (Kaggle style RLE, column-major relative encoding).
Note: these are research outputs, not a medical device.
"""
import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptxseg.engine import _max_prob, forward_probs  # noqa: E402
from ptxseg.metrics import gate_scores, remove_small  # noqa: E402
from ptxseg.pipeline import draw_overlay, load_run_models, preprocess_for_inference  # noqa: E402
from ptxseg.rle import rle_encode  # noqa: E402
from ptxseg.utils import abspath, enter_project_root, get_amp_dtype, get_device, load_json, save_json  # noqa: E402

warnings.filterwarnings("ignore", module="pydicom")

EXTS = {".dcm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_any(path):
    if path.suffix.lower() == ".dcm":
        import pydicom
        ds = pydicom.dcmread(str(path))
        img = ds.pixel_array.astype(np.float32)
        if img.ndim == 3:
            img = img[..., 0]
        if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            img = img.max() - img
        img = (img - img.min()) / max(1e-6, img.max() - img.min()) * 255.0
        return img.astype(np.uint8)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--input", required=True, help="an image file or a folder (searched recursively)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--params", default=None, help="results.json with tuned post-processing (default: first run)")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()
    args.runs = [abspath(r) for r in args.runs]
    args.input, args.out, args.params = abspath(args.input), abspath(args.out), abspath(args.params)
    enter_project_root()

    params = load_json(args.params or Path(args.runs[0]) / "results.json")["postprocess"]
    device = get_device("auto")
    models, cfg = load_run_models(args.runs, device)
    amp_dtype = get_amp_dtype(device, cfg["train"].get("amp", "auto"))
    size = cfg["data"]["image_size"]
    mv = cfg["model"].get("multi_view", True)
    min_area_model = int(params["min_area"])  # already at model resolution
    print(f"Post-processing: {params}")

    inp = Path(args.input)
    files = [inp] if inp.is_file() else sorted(p for p in inp.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images found in {inp}")
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    rows, sub = [], []
    for f in tqdm(files, desc="predict"):
        try:
            gray = read_any(f)
        except Exception as e:
            print("skip", f, e)
            continue
        small, x = preprocess_for_inference(gray, size, mv)
        seg, cls = forward_probs(models, x.to(device), device, amp_dtype, tta=not args.no_tta)
        mx = _max_prob(seg).cpu().numpy()
        cls_np = cls.cpu().numpy() if cls is not None else None
        gate = float(gate_scores(cls_np, mx, params["gate_mode"])[0])
        prob = seg[0].cpu().numpy()
        if gate >= params["gate_thr"]:
            pred = remove_small(prob >= params["pixel_thr"], min_area_model)
        else:
            pred = np.zeros_like(prob, dtype=bool)
        h, w = gray.shape
        pred_full = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / "masks" / f"{f.stem}.png"), pred_full * 255)
        ov = draw_overlay(gray, None, pred_full, f"PTX prob {gate:.2f}")
        cv2.imwrite(str(out / "overlays" / f"{f.stem}.png"), ov)
        rows.append({"file": str(f), "image_id": f.stem, "pneumothorax_score": round(gate, 4),
                     "predicted_pneumothorax": int(pred_full.any()),
                     "area_pixels": int(pred_full.sum()),
                     "area_percent_of_image": round(100.0 * pred_full.mean(), 3)})
        sub.append({"ImageId": f.stem, "EncodedPixels": rle_encode(pred_full)})
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(sub).to_csv(out / "submission.csv", index=False)
    save_json({"runs": args.runs, "postprocess": params}, out / "inference_settings.json")
    n_pos = sum(r["predicted_pneumothorax"] for r in rows)
    print(f"Done: {len(rows)} images, {n_pos} predicted positive. Results in {out.resolve()}")


if __name__ == "__main__":
    main()
