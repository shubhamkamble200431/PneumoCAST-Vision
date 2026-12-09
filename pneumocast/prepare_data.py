"""Prepare the SIIM-ACR pneumothorax data for PneumoCAST / PneumoCAST-Lite.

Converts the raw data (PNG version or DICOM version) into resized PNG
images + binary masks and a meta.csv with a fixed train/val/test split.
The split is created ONCE and is shared by all random seeds, so the three
training runs are directly comparable.

Supported raw layouts (auto detected inside --raw-dir):
  A) PNG version (Kaggle dataset "vbookshelf/pneumothorax-chest-xray-images-and-masks"):
       png_images/*.png, png_masks/*.png, stage_1_train_images.csv, stage_1_test_images.csv
  B) DICOM version (for example "jesperdramsch/siim-acr-pneumothorax-segmentation-data"
     or any folder of SIIM .dcm files named by their ImageId), plus an RLE csv
     (stage_2_train.csv from the competition zip, or train-rle.csv).

Examples
  python prepare_data.py --raw-dir data/raw --rle-csv data/raw/stage_2_train.csv --size 512
  python prepare_data.py --raw-dir data/raw --size 512            (PNG version, masks from PNG)
"""
import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptxseg.rle import rle_decode_many  # noqa: E402


# --------------------------------------------------------------------------
def find_dir(root, name):
    for p in Path(root).rglob(name):
        if p.is_dir():
            return p
    return None


def find_file(root, names):
    for n in names:
        for p in Path(root).rglob(n):
            if p.is_file():
                return p
    return None


def load_rle_table(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    id_col = next((c for c in df.columns if c.lower() == "imageid"), None)
    rle_col = next((c for c in df.columns if "encodedpixels" in c.lower()), None)
    if id_col is None or rle_col is None:
        raise ValueError(f"{path}: expected columns ImageId and EncodedPixels, got {list(df.columns)}")
    df[rle_col] = df[rle_col].astype(str).str.strip()
    table = df.groupby(id_col)[rle_col].apply(list).to_dict()
    n_pos = sum(any(r != "-1" for r in v) for v in table.values())
    print(f"RLE table: {len(table)} labelled images ({n_pos} with pneumothorax) from {path}")
    return table


def safe_name(s):
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(s))


# --------------------------------------------------------------------------
# workers (top level so they work with Windows multiprocessing)
# --------------------------------------------------------------------------
def read_dicom(path):
    import pydicom
    warnings.filterwarnings("ignore", module="pydicom")
    ds = pydicom.dcmread(str(path))
    img = ds.pixel_array.astype(np.float32)
    if img.ndim == 3:
        img = img[..., 0]
    if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
        img = img.max() - img
    lo, hi = float(img.min()), float(img.max())
    img = (img - lo) / max(1e-6, hi - lo) * 255.0
    meta = {"patient_id": str(ds.get("PatientID", "")), "view": str(ds.get("ViewPosition", "")),
            "sex": str(ds.get("PatientSex", "")), "age": str(ds.get("PatientAge", ""))}
    return img.astype(np.uint8), meta


def process_one(job):
    """job: dict with src, kind, image_id, rles, png_mask, out_dir, size, source_split"""
    try:
        meta = {}
        if job["kind"] == "dicom":
            img, meta = read_dicom(job["src"])
        else:
            img = cv2.imread(job["src"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                return {"error": f"cannot read {job['src']}"}
        h, w = img.shape
        if job.get("rles") is not None:
            mask = rle_decode_many(job["rles"], h, w)
        elif job.get("png_mask"):
            m = cv2.imread(job["png_mask"], cv2.IMREAD_GRAYSCALE)
            if m is None:
                return {"error": f"cannot read mask {job['png_mask']}"}
            if m.shape != img.shape:
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (m > 127).astype(np.uint8)
        else:
            return {"error": f"no label for {job['src']}"}
        area_frac = float(mask.mean())
        size = job["size"]
        img_r = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        mask_r = cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        mask_r = (mask_r >= 0.5).astype(np.uint8)
        if mask.any() and not mask_r.any():
            # keep tiny lesions alive after downsizing
            mask_r = (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        fname = safe_name(job["image_id"]) + ".png"
        cv2.imwrite(os.path.join(job["out_dir"], "images", fname), img_r)
        cv2.imwrite(os.path.join(job["out_dir"], "masks", fname), mask_r * 255)
        row = {"file": fname, "image_id": job["image_id"], "has_pneumo": int(mask.any()),
               "mask_area_frac": area_frac, "orig_h": h, "orig_w": w,
               "source_split": job["source_split"], "source_file": job["src"]}
        row.update(meta)
        return row
    except Exception as e:  # report and continue
        return {"error": f"{job.get('src')}: {e}"}


def check_png_vs_rle(job):
    """Agreement between a PNG mask and the RLE mask (validates the RLE decoder)."""
    img = cv2.imread(job["src"], cv2.IMREAD_GRAYSCALE)
    m = cv2.imread(job["png_mask"], cv2.IMREAD_GRAYSCALE)
    if img is None or m is None:
        return None
    a = rle_decode_many(job["rles"], *img.shape) > 0
    b = m > 127
    if a.sum() + b.sum() == 0:
        return 1.0
    return 2.0 * np.logical_and(a, b).sum() / (a.sum() + b.sum())


# --------------------------------------------------------------------------
def build_jobs_png(raw_dir, rle_table, out_dir, size):
    img_dir = find_dir(raw_dir, "png_images")
    mask_dir = find_dir(raw_dir, "png_masks")
    if img_dir is None or mask_dir is None:
        raise FileNotFoundError("png_images / png_masks folders not found under " + str(raw_dir))
    print(f"PNG layout: images={img_dir}  masks={mask_dir}")
    # map new_filename -> original ImageId using the stage_1 csv files
    name_to_id = {}
    for csv in list(Path(raw_dir).rglob("stage_1_*_images.csv")):
        d = pd.read_csv(csv)
        d.columns = [c.strip() for c in d.columns]
        fcol = next((c for c in d.columns if "file" in c.lower()), None)
        icol = next((c for c in d.columns if c.lower() == "imageid"), None)
        if fcol and icol:
            name_to_id.update(dict(zip(d[fcol].astype(str), d[icol].astype(str))))
    print(f"Found ImageId mapping for {len(name_to_id)} PNG files")
    jobs = []
    for p in sorted(img_dir.glob("*.png")):
        image_id = name_to_id.get(p.name, p.stem)
        low = p.name.lower()
        split = "test" if "_test_" in low else ("train" if "_train_" in low else "unknown")
        mpath = mask_dir / p.name
        rles = rle_table.get(image_id) if rle_table is not None else None
        jobs.append({"src": str(p), "kind": "png", "image_id": image_id, "rles": rles,
                     "png_mask": str(mpath) if mpath.exists() else None,
                     "out_dir": str(out_dir), "size": size, "source_split": split})
    return jobs


def build_jobs_dicom(raw_dir, rle_table, out_dir, size):
    if rle_table is None:
        raise ValueError("DICOM layout needs an RLE csv (stage_2_train.csv or train-rle.csv). Use --rle-csv.")
    files = sorted(Path(raw_dir).rglob("*.dcm"))
    print(f"Found {len(files)} DICOM files")
    jobs, unlabeled, seen = [], 0, set()
    for p in files:
        image_id = p.stem
        if image_id not in rle_table:
            try:
                import pydicom
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
                image_id = str(ds.get("SOPInstanceUID", p.stem))
            except Exception:
                pass
        if image_id not in rle_table:
            unlabeled += 1
            continue
        if image_id in seen:
            continue
        seen.add(image_id)
        parts = [x.lower() for x in p.parts]
        split = "test" if any("test" in x for x in parts[-4:-1]) else "train"
        jobs.append({"src": str(p), "kind": "dicom", "image_id": image_id, "rles": rle_table[image_id],
                     "png_mask": None, "out_dir": str(out_dir), "size": size, "source_split": split})
    print(f"Labelled DICOMs: {len(jobs)}   skipped without label: {unlabeled} "
          f"(for example the unlabelled stage_2_images test set)")
    return jobs


def stratified_take(df, frac, rng):
    idx = []
    for _, g in df.groupby("has_pneumo"):
        n = int(round(len(g) * frac))
        idx.extend(rng.choice(g.index.values, size=n, replace=False).tolist())
    return idx


def make_split(df, mode, val_frac, test_frac, seed):
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"
    n_te, n_tr = (df.source_split == "test").sum(), (df.source_split == "train").sum()
    has_official = n_te >= max(20, 0.05 * len(df)) and n_tr >= 100
    if mode == "official" or (mode == "auto" and has_official):
        if not has_official:
            raise ValueError("official split requested but train/test origin is unknown")
        df.loc[df.source_split == "test", "split"] = "test"
        pool = df[df.split == "train"]
        df.loc[stratified_take(pool, val_frac, rng), "split"] = "val"
        used = "official (stage 1 test set as test, val drawn from stage 1 train)"
    else:
        df.loc[stratified_take(df, test_frac, rng), "split"] = "test"
        pool = df[df.split == "train"]
        df.loc[stratified_take(pool, val_frac / (1 - test_frac), rng), "split"] = "val"
        used = f"random stratified (test {test_frac:.0%}, val {val_frac:.0%})"
    return df, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw", help="folder where the downloaded dataset was extracted")
    ap.add_argument("--rle-csv", default="auto", help="path to stage_2_train.csv / train-rle.csv, 'auto' to search raw-dir, 'none' to ignore")
    ap.add_argument("--out-dir", default="data/prepared")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--source", choices=["auto", "png", "dicom"], default="auto")
    ap.add_argument("--split-mode", choices=["auto", "official", "random"], default="auto")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args()
    # relative paths are relative to the project folder (where this file lives)
    here = Path(__file__).resolve().parent
    def _p(x):
        x = Path(x).expanduser()
        if x.is_absolute() or x.exists():
            return x.resolve()
        return (here / x).resolve()
    args.raw_dir, args.out_dir = str(_p(args.raw_dir)), str(_p(args.out_dir))
    if args.rle_csv not in ("auto", "none", "None"):
        args.rle_csv = str(_p(args.rle_csv))

    raw_dir = Path(args.raw_dir)
    if not raw_dir.exists():
        sys.exit(f"Raw folder {raw_dir.resolve()} does not exist. See the guide, section 'Get the data'.")
    out_dir = Path(args.out_dir) / f"size_{args.size}"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    rle_path = None
    if args.rle_csv == "auto":
        rle_path = find_file(raw_dir, ["stage_2_train.csv", "train-rle.csv"])
    elif args.rle_csv.lower() != "none":
        rle_path = Path(args.rle_csv)
        if not rle_path.exists():
            sys.exit(f"RLE csv {rle_path} not found")
    rle_table = load_rle_table(rle_path) if rle_path else None

    source = args.source
    if source == "auto":
        source = "png" if find_dir(raw_dir, "png_images") is not None else "dicom"
    print(f"Source layout: {source}")
    jobs = build_jobs_png(raw_dir, rle_table, out_dir, args.size) if source == "png" \
        else build_jobs_dicom(raw_dir, rle_table, out_dir, args.size)
    if not jobs:
        sys.exit("No labelled images found. Check --raw-dir and the guide.")

    # validate the RLE decoding against the PNG masks when both exist
    if source == "png":
        both = [j for j in jobs if j["rles"] is not None and j["png_mask"]]
        if both:
            pos = [j for j in both if any(r != "-1" for r in j["rles"])][:150]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                agree = [a for a in ex.map(check_png_vs_rle, pos) if a is not None]
            mean_agree = float(np.mean(agree)) if agree else 0.0
            print(f"RLE vs PNG mask agreement on {len(agree)} positive images: mean Dice {mean_agree:.4f}")
            if mean_agree < 0.90:
                print("WARNING: RLE masks and PNG masks disagree, using the PNG masks instead.")
                for j in jobs:
                    j["rles"] = None
            else:
                print("Using the official RLE labels (stage 2 labels) as ground truth.")
        n_missing = sum(1 for j in jobs if j["rles"] is None and not j["png_mask"])
        if n_missing:
            print(f"Dropping {n_missing} images without any label")
            jobs = [j for j in jobs if j["rles"] is not None or j["png_mask"]]

    print(f"Processing {len(jobs)} images at {args.size}x{args.size} with {args.workers} workers ...")
    rows, errors = [], []
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = lambda x, **k: x  # noqa: E731
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in tqdm(ex.map(process_one, jobs, chunksize=16), total=len(jobs)):
            (errors if "error" in r else rows).append(r)
    for e in errors[:20]:
        print("ERROR:", e["error"])
    if errors:
        print(f"{len(errors)} images failed and were skipped")
    df = pd.DataFrame(rows)
    df = df.drop_duplicates("image_id").reset_index(drop=True)
    df, used = make_split(df, args.split_mode, args.val_frac, args.test_frac, args.split_seed)
    df.to_csv(out_dir / "meta.csv", index=False)

    print("\nSplit:", used)
    summary = df.groupby("split").has_pneumo.agg(["count", "sum"]).rename(columns={"count": "images", "sum": "positive"})
    summary["positive_%"] = (100 * summary.positive / summary.images).round(1)
    print(summary.to_string())
    print(f"\nDone. Prepared data written to {out_dir.resolve()}")
    try:
        rel = out_dir.relative_to(here).as_posix()
    except ValueError:
        rel = out_dir.as_posix()
    print(f"In your config file set   data_dir: {rel}")


if __name__ == "__main__":
    main()
