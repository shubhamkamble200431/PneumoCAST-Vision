import json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd

from . import data as D
from .metrics import per_image_stats, summarize, threshold_and_filter
from .models import build_model

ROOT = D.ROOT


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def prep(xb, norm, device):
    x = torch.from_numpy(xb).to(device, non_blocking=True).float().div_(255.0).unsqueeze(1)
    if norm == "unit":
        return x
    if norm == "imagenet1":
        return (x - 0.449) / 0.226
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def bce_dice(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return bce + dice


def compute_loss(out, target):
    if isinstance(out, tuple):
        main, aux = out
        return bce_dice(main.float(), target) + 0.4 * sum(bce_dice(a.float(), target) for a in aux) / len(aux)
    return bce_dice(out.float(), target)


@torch.no_grad()
def predict_probs(model, x, y, idx, cfg, device, bs):
    model.eval(); probs = []
    for xb, _ in D.batches(x, y, idx, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(prep(xb, cfg["norm"], device))
        probs.append(torch.sigmoid(out.float()).squeeze(1).half().cpu())
    return torch.cat(probs)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp); os.replace(tmp, path)


def run(model_name, seed, exp, device="cuda"):
    cfg = exp["models"][model_name]
    run_dir = os.path.join(ROOT, "runs", model_name, f"seed_{seed}")
    ck_dir = os.path.join(ROOT, "checkpoints", model_name, f"seed_{seed}")
    os.makedirs(run_dir, exist_ok=True); os.makedirs(ck_dir, exist_ok=True)
    if os.path.exists(os.path.join(run_dir, "metrics.json")):
        print("already done", model_name, seed); return
    seed_all(seed)
    size, bs, epochs = cfg["size"], cfg["batch_size"], cfg["epochs"]
    x, y, _ = D.load_split("train", size)
    tx, ty, tfiles = D.load_split("test", size)
    tr_idx, va_idx = D.train_val_indices(y, exp["val_fraction"], seed)
    model = build_model(model_name).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best_path, last_path = os.path.join(ck_dir, "best.pth"), os.path.join(ck_dir, "last.pth")
    state = {"epoch": 0, "best": -1.0, "history": [], "train_seconds": 0.0}
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print(f"resumed {model_name} seed {seed} at epoch {state['epoch']}", flush=True)
    print(f"{model_name} seed={seed} train={len(tr_idx)} val={len(va_idx)} test={len(ty)} params={n_params/1e6:.1f}M", flush=True)

    for ep in range(state["epoch"], epochs):
        t0 = time.time(); model.train(); tot, nb = 0.0, 0
        g = torch.Generator(device="cpu"); g.manual_seed(seed * 1000 + ep)
        for xb, yb in D.batches(x, y, tr_idx, bs, shuffle=True, seed=seed * 1000 + ep, drop_last=True):
            xt = prep(xb, cfg["norm"], device); yt = torch.from_numpy(yb).to(device).float().unsqueeze(1)
            if torch.rand(1, generator=g).item() < 0.5:   # batch-level horizontal flip augmentation
                xt, yt = xt.flip(-1), yt.flip(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xt)
            loss = compute_loss(out, yt)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        probs = predict_probs(model, x, y, va_idx, cfg, device, bs * 2)
        gt = np.asarray(y[va_idx])
        vm = summarize(*threshold_and_filter(probs, gt, 0.5, 0))
        state["history"].append({"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_dice": vm["dice"],
                                 "val_dice_pos": vm["dice_pos"], "val_case_f1": vm["case_f1"], "sec": time.time() - t0})
        state["train_seconds"] += time.time() - t0
        if vm["dice"] > state["best"]:
            state["best"] = vm["dice"]; atomic_save(model.state_dict(), best_path)
        state["epoch"] = ep + 1
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last_path)
        pd.DataFrame(state["history"]).to_csv(os.path.join(run_dir, "train_log.csv"), index=False)
        print(f"[{model_name} s{seed}] ep {ep+1}/{epochs} loss {tot/max(nb,1):.4f} val_dice {vm['dice']:.4f} "
              f"val_dice_pos {vm['dice_pos']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # ---- final evaluation with the best-val checkpoint ----
    model.load_state_dict(torch.load(best_path, map_location=device))
    vprobs = predict_probs(model, x, y, va_idx, cfg, device, bs * 2); vgt = np.asarray(y[va_idx])
    scale = (size / 512) ** 2
    grid, best_cfg, best_v = [], (0.5, 0), -1
    for thr in exp["threshold_grid"]:
        for ma in exp["min_area_grid_512"]:
            v = summarize(*threshold_and_filter(vprobs, vgt, thr, int(ma * scale)))["dice"]
            grid.append({"thr": thr, "min_area_512": ma, "val_dice": v})
            if v > best_v: best_v, best_cfg = v, (thr, ma)
    tprobs = predict_probs(model, tx, ty, np.arange(len(ty)), cfg, device, bs * 2); tgt = np.asarray(ty)
    raw = threshold_and_filter(tprobs, tgt, 0.5, 0)
    tuned = threshold_and_filter(tprobs, tgt, best_cfg[0], int(best_cfg[1] * scale))
    res = {"model": model_name, "legacy_id": cfg["legacy"], "seed": seed, "n_params": n_params, "config": cfg,
           "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(ty)),
           "best_val_dice_raw": state["best"], "tuned_threshold": best_cfg[0], "tuned_min_area_512": best_cfg[1],
           "val_tuned_dice": best_v, "test_raw": summarize(*raw), "test_tuned": summarize(*tuned),
           "train_seconds": state["train_seconds"], "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
           "gpu": torch.cuda.get_device_name(0)}
    pd.DataFrame(grid).to_csv(os.path.join(run_dir, "val_threshold_grid.csv"), index=False)
    pd.DataFrame({"file": tfiles, "gt_px": tuned[2], "pred_px_raw": raw[1], "inter_raw": raw[0],
                  "pred_px_tuned": tuned[1], "inter_tuned": tuned[0]}).to_csv(os.path.join(run_dir, "test_per_image.csv"), index=False)
    with open(os.path.join(run_dir, "metrics.json.tmp"), "w") as f:
        json.dump(res, f, indent=2)
    os.replace(os.path.join(run_dir, "metrics.json.tmp"), os.path.join(run_dir, "metrics.json"))
    if os.path.exists(last_path): os.remove(last_path)
    print(f"DONE {model_name} seed {seed}: test dice raw {res['test_raw']['dice']:.4f} tuned {res['test_tuned']['dice']:.4f}", flush=True)
