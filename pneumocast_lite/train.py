"""Train PneumoCAST-Lite for ONE random seed, then evaluate it.

  python train.py --config config.yaml --seed 42
  python train.py --config config.yaml --seed 42 --resume     (continue an interrupted run)

Outputs (in runs/<experiment>/seed_<seed>/):
  best.pt, last.pt, config.yaml, history.csv, train_log.txt,
  results.json (tuned on val, reported on test), test_per_image.csv, figures/
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptxseg.data import BalancedSampler, PTXDataset, load_meta, pos_frac_for_epoch  # noqa: E402
from ptxseg.engine import train_one_epoch, validate_streaming  # noqa: E402
from ptxseg.losses import PTXLoss  # noqa: E402
from ptxseg.model import build_model  # noqa: E402
from ptxseg.pipeline import default_workers, eval_loader, full_evaluation, make_loader  # noqa: E402
from ptxseg.utils import (Logger, ModelEMA, abspath, enter_project_root, apply_overrides, count_parameters, get_amp_dtype,  # noqa: E402
                          get_device, load_config, make_grad_scaler, python_info, save_yaml,
                          seed_everything, warmup_cosine_lambda)


def param_groups(model, lr, enc_lr, wd):
    groups = {"enc_decay": [], "enc_no": [], "dec_decay": [], "dec_no": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith("encoder.")
        no_decay = p.ndim <= 1 or n.endswith(".bias") or "gamma" in n
        key = ("enc" if is_enc else "dec") + ("_no" if no_decay else "_decay")
        groups[key].append(p)
    out = []
    for key, params in groups.items():
        if params:
            out.append({"params": params, "lr": enc_lr if key.startswith("enc") else lr,
                        "weight_decay": 0.0 if key.endswith("_no") else wd})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="run folder (default runs/<experiment>/seed_<seed>)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights (debug only)")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. train.epochs=5")
    args = ap.parse_args()
    args.config, args.out = abspath(args.config), abspath(args.out)
    enter_project_root()

    cfg = apply_overrides(load_config(args.config), args.set)
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    exp = cfg.get("experiment", "pneumocast_lite")
    out_dir = Path(args.out or Path(cfg.get("output_root", "runs")) / exp / f"seed_{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "train_log.txt")
    cfg["seed"] = args.seed
    save_yaml(cfg, out_dir / "config.yaml")

    seed_everything(args.seed, cfg["train"].get("deterministic", False))
    device = get_device(cfg["train"].get("device", "auto"))
    amp_dtype = get_amp_dtype(device, cfg["train"].get("amp", "auto"))
    log(f"{python_info()} | device {device} "
        f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''} | AMP {amp_dtype}")
    log(f"Run folder: {out_dir.resolve()}  seed={args.seed}")

    # ---------------- data ----------------
    dcfg, tcfg = cfg["data"], cfg["train"]
    df = load_meta(dcfg["data_dir"], dcfg.get("max_per_split"), seed=0)
    train_df = df[df.split == "train"].reset_index(drop=True)
    log(f"Images: train {len(train_df)} (pos {int(train_df.has_pneumo.sum())}), "
        f"val {(df.split == 'val').sum()}, test {(df.split == 'test').sum()}")
    workers = default_workers(tcfg.get("num_workers", "auto"))
    train_ds = PTXDataset(train_df, dcfg["data_dir"], dcfg["image_size"], train=True,
                          aug_cfg=cfg.get("augment", {}), multi_view=cfg["model"].get("multi_view", True),
                          seed=args.seed)
    sampler = BalancedSampler(train_df.has_pneumo.values, len(train_df),
                              tcfg.get("pos_frac_start", 0.5), seed=args.seed)
    train_loader = make_loader(train_ds, tcfg["batch_size"], sampler=sampler, workers=workers,
                               seed=args.seed, drop_last=True, persistent=True)
    val_loader, _ = eval_loader(cfg, df, "val", workers)

    # ---------------- model ----------------
    model = build_model(cfg["model"]).to(device)
    log(f"PneumoCAST-Lite with encoder {cfg['model']['encoder']}: {count_parameters(model) / 1e6:.1f} M parameters")
    optimizer = torch.optim.AdamW(param_groups(model, tcfg["lr"], tcfg["encoder_lr"], tcfg["weight_decay"]))
    steps_per_epoch = max(1, len(train_loader) // tcfg.get("grad_accum", 1))
    total_steps = steps_per_epoch * tcfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine_lambda(total_steps, int(steps_per_epoch * tcfg.get("warmup_epochs", 1)),
                                        tcfg.get("min_lr_ratio", 0.01)))
    scaler = make_grad_scaler(amp_dtype == torch.float16)
    ema = ModelEMA(model, tcfg.get("ema_decay", 0.999)) if tcfg.get("ema", True) else None
    criterion = PTXLoss(cfg["loss"])

    start_epoch, best_score, history, bad_epochs = 0, -1.0, [], 0
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        start_epoch, best_score = ck["epoch"] + 1, ck["best_score"]
        history, bad_epochs = ck.get("history", []), ck.get("bad_epochs", 0)
        log(f"Resumed from epoch {start_epoch}, best score so far {best_score:.4f}")

    select_metric = tcfg.get("select_metric", "dice_imagewise_mean")
    patience = tcfg.get("early_stop_patience", 0)
    for epoch in range(start_epoch, tcfg["epochs"]):
        t0 = time.time()
        pf = pos_frac_for_epoch(epoch, tcfg["epochs"], tcfg.get("pos_frac_start", 0.5), tcfg.get("pos_frac_end", 0.3))
        sampler.set_epoch(epoch, pf)
        losses = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, ema, device,
                                 amp_dtype, tcfg.get("grad_accum", 1), tcfg.get("clip_grad", 1.0), epoch, log=log)
        eval_model = ema.ema if ema is not None else model
        vm = validate_streaming([eval_model], val_loader, device, amp_dtype, tta=False)
        score = vm[select_metric]
        row = {"epoch": epoch, "pos_frac": round(pf, 3), "lr": optimizer.param_groups[-1]["lr"],
               **{f"loss_{k}": round(v, 5) for k, v in losses.items()},
               **{f"val_{k}": round(v, 5) for k, v in vm.items()}, "time_s": round(time.time() - t0, 1)}
        history.append(row)
        improved = score > best_score
        if improved:
            best_score, bad_epochs = score, 0
            torch.save({"model": eval_model.state_dict(), "config": cfg, "epoch": epoch,
                        "val": vm, "seed": args.seed}, best_path)
        else:
            bad_epochs += 1
        log(f"epoch {epoch + 1}/{tcfg['epochs']}  loss {losses['total']:.4f}  "
            f"val Dice(img) {vm['dice_imagewise_mean']:.4f} tuned {vm['dice_imagewise_tuned']:.4f}  "
            f"Dice(pos) {vm['dice_positive_mean']:.4f}  "
            f"sens {vm['case_sensitivity']:.3f} spec {vm['case_specificity']:.3f} AUC {vm['case_auc']:.4f}  "
            f"pos_frac {pf:.2f}  {row['time_s']:.0f}s {'*best*' if improved else ''}")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None, "epoch": epoch,
                    "best_score": best_score, "history": history, "bad_epochs": bad_epochs}, last_path)
        if patience and bad_epochs >= patience:
            log(f"Early stopping: no improvement for {patience} epochs")
            break

    plot_history(history, out_dir / "training_curves.png")

    # ---------------- final evaluation ----------------
    log("Training finished. Loading best checkpoint for validation tuning and test evaluation.")
    del train_loader
    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    final = build_model(cfg["model"], pretrained_override=False)
    final.load_state_dict(ck["model"])
    final.to(device).eval()
    res = full_evaluation([final], cfg, device, amp_dtype, out_dir, log=log, tag=f"seed {args.seed}")
    res["best_epoch"] = int(ck["epoch"]) + 1
    res["seed"] = args.seed
    from ptxseg.utils import save_json
    save_json(res, out_dir / "results.json")
    log(f"All done. Results: {(out_dir / 'results.json').resolve()}")


def plot_history(history, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not history:
        return
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch + 1, h.loss_total, label="train loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    for k in ["val_dice_imagewise_tuned", "val_dice_positive_mean", "val_case_auc"]:
        if k in h:
            ax[1].plot(h.epoch + 1, h[k], label=k.replace("val_", ""))
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
