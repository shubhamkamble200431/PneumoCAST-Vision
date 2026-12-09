"""Train PneumoCAST-Lite with several random seeds, one after the other, then
evaluate the seed ensemble and write the mean +/- std summary.

  python run_all_seeds.py --config config.yaml
  python run_all_seeds.py --config config.yaml --seeds 42 123 2026

Safe to re-run: finished seeds are skipped, interrupted seeds are resumed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ptxseg.utils import abspath, apply_overrides, enter_project_root, load_config  # noqa: E402


def run(cmd):
    print("\n>>> " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=str(HERE))
    if r.returncode != 0:
        sys.exit(f"Command failed with exit code {r.returncode}. Fix the error above, then run this script again "
                 f"(finished seeds will be skipped, the interrupted one resumed).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--no-ensemble", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides passed to every run")
    args = ap.parse_args()
    args.config = abspath(args.config)
    enter_project_root()

    cfg = apply_overrides(load_config(args.config), args.set)
    seeds = args.seeds or cfg.get("seeds", [42, 123, 2026])
    exp_dir = Path(cfg.get("output_root", "runs")) / cfg.get("experiment", "pneumocast_lite")
    print(f"Experiment folder: {exp_dir.resolve()}\nSeeds: {seeds}")

    run_dirs = []
    for s in seeds:
        rd = exp_dir / f"seed_{s}"
        run_dirs.append(rd)
        if (rd / "results.json").exists():
            print(f"Seed {s}: already finished, skipping")
            continue
        cmd = [sys.executable, "train.py", "--config", args.config, "--seed", s, "--out", rd]
        if (rd / "last.pt").exists():
            cmd.append("--resume")
        if args.set:
            cmd += ["--set", *args.set]
        run(cmd)

    if not args.no_ensemble and len(run_dirs) > 1:
        cmd = [sys.executable, "evaluate.py", "--runs", *run_dirs, "--out", exp_dir / "ensemble"]
        if args.set:
            cmd += ["--set", *args.set]
        run(cmd)
    run([sys.executable, "aggregate_results.py", "--exp-dir", exp_dir])


if __name__ == "__main__":
    main()
