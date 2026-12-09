"""Shared helpers used by train.py, evaluate.py and predict.py."""
import platform
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import PTXDataset, load_meta, make_views
from .engine import predict_collect
from .metrics import evaluate_predictions, search_postprocessing
from .model import build_model
from .utils import save_json, worker_init_fn


def default_workers(cfg_value):
    if cfg_value is not None and str(cfg_value) != "auto":
        return int(cfg_value)
    # Windows starts workers with "spawn" which is slower; keep it moderate
    return 2 if platform.system() == "Windows" else 4


def make_loader(ds, batch_size, shuffle=False, sampler=None, workers=0, seed=0, drop_last=False, persistent=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle if sampler is None else False,
                      sampler=sampler, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=drop_last, worker_init_fn=worker_init_fn, generator=g,
                      persistent_workers=bool(persistent and workers > 0))


def eval_loader(cfg, df, split, workers):
    sub = df[df.split == split].reset_index(drop=True)
    ds = PTXDataset(sub, cfg["data"]["data_dir"], cfg["data"]["image_size"], train=False,
                    multi_view=cfg["model"].get("multi_view", True))
    bs = cfg["eval"].get("batch_size", cfg["train"]["batch_size"])
    return make_loader(ds, bs, workers=workers), sub


def search_grid(cfg):
    size = cfg["data"]["image_size"]
    pp = cfg["eval"]["postprocess_grid"]
    scale = (size / 1024.0) ** 2
    return {
        "pixel_thrs": pp["pixel_thrs"],
        "gate_thrs": pp["gate_thrs"],
        "gate_modes": pp["gate_modes"],
        # min areas are given at the original 1024x1024 resolution
        "min_areas": [int(round(a * scale)) for a in pp["min_areas_1024"]],
    }


def load_run_models(run_dirs, device):
    models, cfg0 = [], None
    for rd in run_dirs:
        rd = Path(rd)
        ckpt = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        m = build_model(cfg["model"], pretrained_override=False)
        m.load_state_dict(ckpt["model"])
        m.to(device).eval()
        models.append(m)
        cfg0 = cfg0 or cfg
    return models, cfg0


def draw_overlay(gray, gt, pred, title=None):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    over = rgb.copy()
    over[pred > 0] = (0.5 * over[pred > 0] + 0.5 * np.array([0, 215, 255])).astype(np.uint8)  # yellow fill
    for m, col in ((gt, (255, 80, 0)), (pred, (0, 0, 255))):
        if m is not None and m.any():
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(over, cnts, -1, col, 2)
    if title:
        cv2.putText(over, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return over


def save_examples(out_dir, sub_df, data_dir, pred_out, params, per_image, n_each=4):
    """Best / median / worst positive cases (blue = ground truth, red = prediction)."""
    from .metrics import gate_scores, postprocess
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = [i for i, p in enumerate(per_image) if p["has_gt"]]
    if not pos:
        return
    pos_sorted = sorted(pos, key=lambda i: per_image[i]["dice"])
    picks = {"worst": pos_sorted[:n_each], "median": pos_sorted[len(pos_sorted) // 2 - n_each // 2:][:n_each],
             "best": pos_sorted[-n_each:]}
    gs = gate_scores(pred_out["cls_probs"], pred_out["max_probs"], params["gate_mode"])
    for name, idxs in picks.items():
        tiles = []
        for i in idxs:
            row = sub_df.iloc[int(pred_out["index"][i])]
            gray = cv2.imread(str(Path(data_dir) / "images" / row["file"]), cv2.IMREAD_GRAYSCALE)
            prob = pred_out["probs"][i]
            if gray.shape != prob.shape:
                gray = cv2.resize(gray, prob.shape[::-1])
            pred = postprocess(prob, gs[i], params)
            tiles.append(draw_overlay(gray, pred_out["gts"][i], pred, f"Dice {per_image[i]['dice']:.3f}"))
        if tiles:
            cv2.imwrite(str(out_dir / f"examples_{name}.png"), np.concatenate(tiles, axis=1))


def full_evaluation(models, cfg, device, amp_dtype, out_dir, log=print, tag="model"):
    """Tune post-processing on val, then evaluate on test. Writes results.json."""
    out_dir = Path(out_dir)
    df = load_meta(cfg["data"]["data_dir"], cfg["data"].get("max_per_split"), seed=0)
    workers = default_workers(cfg["train"].get("num_workers", "auto"))
    tta = cfg["eval"].get("tta", True)

    val_loader, val_df = eval_loader(cfg, df, "val", workers)
    log(f"[{tag}] predicting validation set ({len(val_df)} images, TTA={tta}) ...")
    val_out = predict_collect(models, val_loader, device, amp_dtype, tta, desc="val-predict")
    params, val_best = search_postprocessing(val_out["probs"], val_out["gts"], val_out["cls_probs"],
                                             val_out["max_probs"], search_grid(cfg), log=log)
    val_metrics, _ = evaluate_predictions(val_out["probs"], val_out["gts"], val_out["cls_probs"],
                                          val_out["max_probs"], params)
    del val_out

    test_loader, test_df = eval_loader(cfg, df, "test", workers)
    log(f"[{tag}] predicting test set ({len(test_df)} images, TTA={tta}) ...")
    test_out = predict_collect(models, test_loader, device, amp_dtype, tta, desc="test-predict")
    test_metrics, per_image = evaluate_predictions(test_out["probs"], test_out["gts"], test_out["cls_probs"],
                                                   test_out["max_probs"], params)
    default_params = {"gate_mode": "cls" if test_out["cls_probs"] is not None else "max",
                      "gate_thr": 0.5, "pixel_thr": 0.5, "min_area": 0}
    test_default, _ = evaluate_predictions(test_out["probs"], test_out["gts"], test_out["cls_probs"],
                                           test_out["max_probs"], default_params)

    pi = pd.DataFrame(per_image)
    pi.insert(0, "image_id", [test_df.iloc[int(k)]["image_id"] for k in test_out["index"]])
    pi.to_csv(out_dir / "test_per_image.csv", index=False)
    save_examples(out_dir / "figures", test_df, cfg["data"]["data_dir"], test_out, params, per_image)

    results = {"postprocess": params, "val_tuned": val_metrics, "test": test_metrics,
               "test_default_thresholds": test_default, "eval_resolution": cfg["data"]["image_size"],
               "tta_hflip": tta}
    save_json(results, out_dir / "results.json")
    log(f"[{tag}] TEST  image-wise Dice {test_metrics['dice_imagewise_mean']:.4f} | "
        f"positive-only Dice {test_metrics['dice_positive_mean']:.4f} | "
        f"case sens {test_metrics['case_sensitivity']:.4f} spec {test_metrics['case_specificity']:.4f} "
        f"AUC {test_metrics['case_auc']:.4f}")
    return results


def preprocess_for_inference(gray, size, multi_view=True):
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA if gray.shape[0] > size else cv2.INTER_LINEAR)
    return g, torch.from_numpy(make_views(g, multi_view))[None]
