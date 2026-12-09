import numpy as np
import cv2


def per_image_stats(pred, gt):
    """pred, gt: (N,H,W) bool/uint8 arrays or torch tensors -> dict of per-image inter/psum/tsum numpy arrays."""
    import torch
    if isinstance(pred, torch.Tensor):
        p = pred.flatten(1).float(); g = gt.flatten(1).float()
        return {"inter": (p * g).sum(1).cpu().numpy(), "psum": p.sum(1).cpu().numpy(), "tsum": g.sum(1).cpu().numpy()}
    p = pred.reshape(len(pred), -1).astype(np.float64); g = gt.reshape(len(gt), -1).astype(np.float64)
    return {"inter": (p * g).sum(1), "psum": p.sum(1), "tsum": g.sum(1)}


def summarize(inter, psum, tsum):
    """SIIM-style metrics. Empty GT & empty pred counts as Dice/IoU = 1."""
    inter, psum, tsum = map(np.asarray, (inter, psum, tsum))
    union = psum + tsum - inter
    both_empty = (psum == 0) & (tsum == 0)
    dice = np.where(both_empty, 1.0, 2 * inter / np.maximum(psum + tsum, 1e-9))
    iou = np.where(both_empty, 1.0, inter / np.maximum(union, 1e-9))
    pos = tsum > 0
    gp, pp = tsum > 0, psum > 0
    tp, fp, fn, tn = int((gp & pp).sum()), int((~gp & pp).sum()), int((gp & ~pp).sum()), int((~gp & ~pp).sum())
    div = lambda a, b: a / b if b > 0 else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "dice": float(dice.mean()), "iou": float(iou.mean()),
        "dice_pos": float(dice[pos].mean()) if pos.any() else float("nan"),
        "iou_pos": float(iou[pos].mean()) if pos.any() else float("nan"),
        "pixel_dice": float(div(2 * inter.sum(), psum.sum() + tsum.sum())),
        "pixel_precision": float(div(inter.sum(), psum.sum())), "pixel_recall": float(div(inter.sum(), tsum.sum())),
        "case_acc": div(tp + tn, tp + tn + fp + fn), "case_precision": prec, "case_recall": rec,
        "case_f1": div(2 * prec * rec, prec + rec), "case_specificity": div(tn, tn + fp),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def threshold_and_filter(probs, gt, thr, min_area):
    """probs: (N,H,W) float tensor (cpu); gt: (N,H,W) uint8 np. Returns per-image stats after threshold + small-component removal."""
    n = len(gt)
    inter = np.zeros(n); psum = np.zeros(n); tsum = gt.reshape(n, -1).sum(1).astype(np.float64)
    binm = (probs > thr).numpy().astype(np.uint8)
    for i in range(n):
        m = binm[i]
        if min_area > 0 and m.any():
            k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(k, dtype=bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
            m = keep[lab].astype(np.uint8)
        psum[i] = m.sum(); inter[i] = (m & gt[i]).sum()
    return inter, psum, tsum
