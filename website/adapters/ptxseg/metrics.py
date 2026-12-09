"""Metrics, post-processing and validation-based threshold search.

Post-processing ("triplet"):
  1. gate: if the image-level score < gate_thr, the mask is set to empty
  2. pixel threshold: prob >= pixel_thr
  3. small component removal: connected components smaller than min_area
     (in pixels at the evaluation resolution) are deleted
"""
import itertools

import cv2
import numpy as np


def dice_single(pred, gt):
    ps, gs = int(pred.sum()), int(gt.sum())
    if ps == 0 and gs == 0:
        return 1.0
    return 2.0 * float(np.logical_and(pred, gt).sum()) / (ps + gs)


def iou_single(pred, gt):
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum()) / union


def remove_small(binary, min_area):
    if min_area <= 0 or binary.sum() == 0:
        return binary
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def gate_scores(cls_prob, max_prob, mode):
    if mode == "cls" and cls_prob is not None:
        return cls_prob
    if mode == "max" or cls_prob is None:
        return max_prob
    return 0.5 * (cls_prob + max_prob)  # "mean"


def postprocess(prob_u8, gate_score, params):
    """prob_u8: HxW uint8 (prob*255). Returns a boolean mask."""
    if gate_score < params["gate_thr"]:
        return np.zeros(prob_u8.shape, dtype=bool)
    b = prob_u8 >= int(round(params["pixel_thr"] * 255))
    return remove_small(b, int(params["min_area"]))


def roc_auc(scores, labels):
    """Rank-based AUC (Mann-Whitney U); returns nan if only one class."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    n_pos, n_neg = labels.sum(), (1 - labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def search_postprocessing(probs, gts, cls_probs, max_probs, grid, log=print):
    """Grid search on the validation set maximising image-wise mean Dice."""
    n = len(probs)
    labels = np.array([g.any() for g in gts])
    gt_sums = np.array([int(g.sum()) for g in gts])
    gate_modes = [m for m in grid["gate_modes"] if not (m in ("cls", "mean") and cls_probs is None)]
    if not gate_modes:
        gate_modes = ["max"]
    min_areas = sorted(set(int(a) for a in grid["min_areas"]))
    pixel_thrs = list(grid["pixel_thrs"])
    gate_thrs = np.asarray(grid["gate_thrs"], dtype=np.float64)

    # dice when the mask is forced empty
    dice_empty = np.where(labels, 0.0, 1.0)
    # seg_dice[t, a, i]: dice of image i with pixel thr t and min area a (no gating)
    seg_dice = np.zeros((len(pixel_thrs), len(min_areas), n), dtype=np.float32)
    for ti, t in enumerate(pixel_thrs):
        thr = int(round(t * 255))
        for i in range(n):
            b = (probs[i] >= thr).astype(np.uint8)
            if b.sum() == 0:
                seg_dice[ti, :, i] = 1.0 if gt_sums[i] == 0 else 0.0
                continue
            ncomp, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
            if gt_sums[i] > 0:
                inter = np.bincount(lab[gts[i]].ravel(), minlength=ncomp)[1:].astype(np.int64)
            else:
                inter = np.zeros(ncomp - 1, dtype=np.int64)
            for ai, a in enumerate(min_areas):
                keep = areas >= a
                ps = int(areas[keep].sum())
                it = int(inter[keep].sum())
                if ps == 0 and gt_sums[i] == 0:
                    seg_dice[ti, ai, i] = 1.0
                else:
                    seg_dice[ti, ai, i] = 2.0 * it / (ps + gt_sums[i])

    best = None
    for mode in gate_modes:
        gs = gate_scores(cls_probs, max_probs, mode)
        for ti, ai in itertools.product(range(len(pixel_thrs)), range(len(min_areas))):
            sd = seg_dice[ti, ai]
            for g in gate_thrs:
                d = np.where(gs >= g, sd, dice_empty).mean()
                if best is None or d > best[0] + 1e-9:
                    best = (float(d), {"gate_mode": mode, "gate_thr": float(g),
                                       "pixel_thr": float(pixel_thrs[ti]), "min_area": int(min_areas[ai])})
    log(f"Best validation image-wise Dice {best[0]:.4f} with {best[1]}")
    return best[1], best[0]


def evaluate_predictions(probs, gts, cls_probs, max_probs, params):
    """Full metric set for a list of probability maps and ground truths."""
    gs_all = gate_scores(cls_probs, max_probs, params["gate_mode"])
    dices, ious, pos_dices, pos_ious = [], [], [], []
    tp = fp = tn = fn = 0
    inter_tot = pred_tot = gt_tot = 0
    per_image = []
    for i in range(len(probs)):
        pred = postprocess(probs[i], gs_all[i], params)
        gt = gts[i]
        d, j = dice_single(pred, gt), iou_single(pred, gt)
        dices.append(d)
        ious.append(j)
        has_gt, has_pred = bool(gt.any()), bool(pred.any())
        if has_gt:
            pos_dices.append(d)
            pos_ious.append(j)
        if has_gt and has_pred:
            tp += 1
        elif has_gt:
            fn += 1
        elif has_pred:
            fp += 1
        else:
            tn += 1
        inter_tot += int(np.logical_and(pred, gt).sum())
        pred_tot += int(pred.sum())
        gt_tot += int(gt.sum())
        per_image.append({"dice": d, "iou": j, "has_gt": int(has_gt), "has_pred": int(has_pred),
                          "gate_score": float(gs_all[i]), "gt_area": int(gt.sum()), "pred_area": int(pred.sum())})
    labels = np.array([p["has_gt"] for p in per_image])
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    res = {
        "n_images": len(probs),
        "n_positive": int(labels.sum()),
        "dice_imagewise_mean": float(np.mean(dices)),
        "iou_imagewise_mean": float(np.mean(ious)),
        "dice_positive_mean": float(np.mean(pos_dices)) if pos_dices else float("nan"),
        "iou_positive_mean": float(np.mean(pos_ious)) if pos_ious else float("nan"),
        "dice_global": 2.0 * inter_tot / max(1, pred_tot + gt_tot),
        "case_sensitivity": sens,
        "case_specificity": spec,
        "case_precision": prec,
        "case_f1": 2 * prec * sens / max(1e-9, prec + sens),
        "case_accuracy": (tp + tn) / max(1, len(probs)),
        "case_auc": roc_auc(gs_all, labels),
        "case_auc_cls_head": roc_auc(cls_probs, labels) if cls_probs is not None else float("nan"),
        "case_auc_max_prob": roc_auc(max_probs, labels),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    return res, per_image


class StreamingValMetrics:
    """Cheap metrics computed every epoch during training.

    "dice_imagewise_mean" uses fixed thresholds (pixel 0.5, gate 0.5).
    "dice_imagewise_tuned" picks the best gate threshold on the fly, which
    makes checkpoint selection robust to calibration drift of the gate.
    """

    GATE_GRID = np.round(np.arange(0.1, 0.951, 0.05), 3)

    def __init__(self, pixel_thr=0.5, gate_thr=0.5):
        self.pixel_thr = pixel_thr
        self.gate_thr = gate_thr
        self.seg_dices, self.scores, self.labels = [], [], []

    def update(self, prob, gt, gate_score):
        pred = prob >= self.pixel_thr
        self.seg_dices.append(dice_single(pred, gt))
        self.scores.append(float(gate_score))
        self.labels.append(int(gt.any()))

    def compute(self):
        if not self.labels:
            return {}
        sd = np.asarray(self.seg_dices)
        sc = np.asarray(self.scores)
        lab = np.asarray(self.labels).astype(bool)
        empty = np.where(lab, 0.0, 1.0)

        def at(g):
            return np.where(sc >= g, sd, empty)

        fixed = at(self.gate_thr)
        tuned = max(float(at(g).mean()) for g in self.GATE_GRID)
        gated_pos = sc >= self.gate_thr
        tp = int((gated_pos & lab).sum())
        fn = int((~gated_pos & lab).sum())
        tn = int((~gated_pos & ~lab).sum())
        fp = int((gated_pos & ~lab).sum())
        return {
            "dice_imagewise_mean": float(fixed.mean()),
            "dice_imagewise_tuned": tuned,
            "dice_positive_mean": float(sd[lab].mean()) if lab.any() else 0.0,
            "case_sensitivity": tp / max(1, tp + fn),
            "case_specificity": tn / max(1, tn + fp),
            "case_auc": roc_auc(sc, lab.astype(int)),
        }
