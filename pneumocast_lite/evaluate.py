"""Evaluate one trained run, or an ensemble of several runs (for example the 3 seeds).

  python evaluate.py --runs runs/pneumocast_lite/seed_42
  python evaluate.py --runs runs/pneumocast_lite/seed_42 runs/pneumocast_lite/seed_123 runs/pneumocast_lite/seed_2026 --out runs/pneumocast_lite/ensemble

Post-processing thresholds are always tuned on the validation split and then
applied unchanged to the test split.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ptxseg.pipeline import full_evaluation, load_run_models  # noqa: E402
from ptxseg.utils import Logger, abspath, enter_project_root, apply_overrides, get_amp_dtype, get_device  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="one or more run folders containing best.pt")
    ap.add_argument("--out", default=None, help="output folder (default: the single run folder)")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. eval.tta=false")
    args = ap.parse_args()
    args.runs = [abspath(r) for r in args.runs]
    args.out = abspath(args.out)
    enter_project_root()

    for r in args.runs:
        if not (Path(r) / "best.pt").exists():
            sys.exit(f"{r} has no best.pt. Train that seed first.")
    out = Path(args.out or (args.runs[0] if len(args.runs) == 1 else Path(args.runs[0]).parent / "ensemble"))
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "eval_log.txt")
    device = get_device("auto")
    models, cfg = load_run_models(args.runs, device)
    cfg = apply_overrides(cfg, args.set)
    amp_dtype = get_amp_dtype(device, cfg["train"].get("amp", "auto"))
    tag = "ensemble of " + ", ".join(Path(r).name for r in args.runs) if len(args.runs) > 1 else Path(args.runs[0]).name
    log(f"Evaluating {tag} on {device}")
    res = full_evaluation(models, cfg, device, amp_dtype, out, log=log, tag=tag)
    res["runs"] = [str(r) for r in args.runs]
    from ptxseg.utils import save_json
    save_json(res, out / "results.json")
    log(f"Saved {out / 'results.json'}")


if __name__ == "__main__":
    main()
