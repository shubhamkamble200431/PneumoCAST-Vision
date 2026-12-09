"""Collect runs/*/seed_*/metrics.json -> results/summary/{per_run.csv, mean_variance.csv, mean_std.md, bar plot}."""
import glob, json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for f in sorted(glob.glob(f"{ROOT}/runs/*/seed_*/metrics.json")):
    r = json.load(open(f))
    for mode in ("raw", "tuned"):
        d = {"model": r["model"], "legacy_id": r["legacy_id"], "seed": r["seed"], "postproc": mode, "n_params_M": r["n_params"] / 1e6,
             "train_min": r["train_seconds"] / 60, "peak_mem_gb": r["peak_mem_gb"]}
        d.update({k: v for k, v in r[f"test_{mode}"].items()})
        rows.append(d)
if not rows:
    raise SystemExit("no finished runs yet")
df = pd.DataFrame(rows)
out = f"{ROOT}/results/summary"; os.makedirs(out, exist_ok=True)
df.to_csv(f"{out}/per_run.csv", index=False)
metrics = ["dice", "iou", "dice_pos", "iou_pos", "pixel_dice", "pixel_precision", "pixel_recall",
           "case_acc", "case_precision", "case_recall", "case_f1", "case_specificity"]
agg = []
for (model, legacy, pp), g in df.groupby(["model", "legacy_id", "postproc"], sort=False):
    row = {"model": model, "legacy_id": legacy, "postproc": pp, "n_seeds": len(g), "seeds": ",".join(map(str, sorted(g.seed)))}
    for m in metrics:
        row[f"{m}_mean"] = g[m].mean(); row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else np.nan
        row[f"{m}_var"] = g[m].var(ddof=1) if len(g) > 1 else np.nan
    agg.append(row)
agg = pd.DataFrame(agg); agg.to_csv(f"{out}/mean_variance.csv", index=False)
with open(f"{out}/mean_std.md", "w") as f:
    for pp in ("raw", "tuned"):
        f.write(f"\n### Test set, post-processing = {pp} (mean ± std over seeds; sample variance in mean_variance.csv)\n\n")
        f.write("| Model | Legacy | Seeds | Dice (SIIM) | IoU | Dice (pos. only) | Case F1 | Case Recall | Case Spec. |\n|---|---|---|---|---|---|---|---|---|\n")
        for _, r in agg[agg.postproc == pp].iterrows():
            c = lambda m: f"{r[m+'_mean']:.4f} ± {r[m+'_std']:.4f}" if r["n_seeds"] > 1 else f"{r[m+'_mean']:.4f}"
            f.write(f"| {r.model} | {r.legacy_id} | {r.n_seeds} | {c('dice')} | {c('iou')} | {c('dice_pos')} | {c('case_f1')} | {c('case_recall')} | {c('case_specificity')} |\n")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, m, t in zip(ax, ["dice", "dice_pos"], ["Dice (SIIM, empty=1)", "Dice (positive images only)"]):
        s = agg[agg.postproc == "tuned"]
        a.bar(s.model, s[m + "_mean"], yerr=s[m + "_std"].fillna(0), capsize=4, color="#4C78A8"); a.set_title(t + " - test, mean ± std")
        a.tick_params(axis="x", rotation=40)
    plt.tight_layout(); plt.savefig(f"{out}/dice_mean_std.png", dpi=150)
except Exception as e:
    print("plot skipped", e)
print(open(f"{out}/mean_std.md").read())
