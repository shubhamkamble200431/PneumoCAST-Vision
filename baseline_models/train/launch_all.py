"""Non-slurm job scheduler for 7 models x 3 seeds. Packs jobs onto GPUs by FREE VRAM (nvidia-smi), skips unhealthy GPUs,
retries failed/OOM jobs (runs resume from last.pth), and never touches GPUs outside --gpus.
  start : nohup python train/launch_all.py --gpus 0,1,6 > logs/scheduler.out 2>&1 &
  stop  : touch STOP   (no new launches; running jobs finish)        status: cat logs/scheduler_status.json
"""
import argparse, json, os, shutil, subprocess, sys, time
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default="0,1,6"); ap.add_argument("--margin_gb", type=float, default=2.5)
ap.add_argument("--max_per_gpu", type=int, default=4); ap.add_argument("--min_disk_gb", type=float, default=15)
ap.add_argument("--poll", type=int, default=30); ap.add_argument("--max_fail", type=int, default=8)
a = ap.parse_args()
GPUS = [int(g) for g in a.gpus.split(",")]
exp = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment.yaml")))
env = dict(os.environ, TORCH_HOME=f"{ROOT}/.cache/torch", HF_HOME=f"{ROOT}/.cache/hf", XDG_CACHE_HOME=f"{ROOT}/.cache",
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4")
for k in ("TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_CACHE"):
    env.pop(k, None)
os.makedirs(f"{ROOT}/logs", exist_ok=True)


def log(msg):
    print(time.strftime("%F %T"), msg, flush=True)


def done(m, s): return os.path.exists(f"{ROOT}/runs/{m}/seed_{s}/metrics.json")


def free_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {int(l.split(",")[0]): float(l.split(",")[1]) for l in out.strip().splitlines()}


bad_until = {}          # gpu -> time until which it's considered unhealthy


def healthy(g):
    if time.time() < bad_until.get(g, 0): return False
    r = subprocess.run([PY, "-c", "import torch;torch.ones(1,device='cuda')"], env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), capture_output=True, text=True)
    if r.returncode != 0:
        bad_until[g] = time.time() + 600; log(f"GPU {g} failed CUDA init; ignoring for 10 min"); return False
    return True


# queue: seed-major so every model gets seed 1 first, heavy models first within a seed
order = sorted(exp["models"], key=lambda m: -exp["models"][m]["est_mem_gb"])
queue = [(m, s) for s in exp["seeds"] for m in order]
running = {}            # (m,s) -> dict(proc, gpu, t0)
fails = {}; not_before = {}; last_launch = {}
log(f"scheduler up. gpus={GPUS} jobs={len(queue)} done={sum(done(m, s) for m, s in queue)}")
while True:
    for key, j in list(running.items()):
        rc = j["proc"].poll()
        if rc is None: continue
        del running[key]
        if done(*key):
            log(f"FINISHED {key} on GPU {j['gpu']} in {(time.time()-j['t0'])/60:.1f} min")
        else:
            fails[key] = fails.get(key, 0) + 1; not_before[key] = time.time() + 120
            log(f"FAILED rc={rc} {key} on GPU {j['gpu']} (fail #{fails[key]}) - will retry; see logs/{key[0]}_seed{key[1]}.log")
    pending = [k for k in queue if not done(*k) and k not in running and fails.get(k, 0) < a.max_fail]
    stop = os.path.exists(f"{ROOT}/STOP")
    if not pending and not running:
        log("all jobs finished"); break
    if not stop and pending and shutil.disk_usage("/raid").free / 2**30 > a.min_disk_gb:
        fm = free_mb()
        for key in pending:
            if time.time() < not_before.get(key, 0): continue
            m, s = key; need = exp["models"][m]["est_mem_gb"] * 1024
            for g in sorted(GPUS, key=lambda g: -fm.get(g, 0)):
                n_on = sum(1 for j in running.values() if j["gpu"] == g)
                if n_on >= a.max_per_gpu or time.time() - last_launch.get(g, 0) < 90: continue
                if fm.get(g, 0) < need + a.margin_gb * 1024: continue
                if not healthy(g): continue
                logf = open(f"{ROOT}/logs/{m}_seed{s}.log", "a")
                p = subprocess.Popen([PY, f"{os.path.dirname(os.path.abspath(__file__))}/run_one.py", m, str(s)], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                     env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), start_new_session=True)
                running[key] = {"proc": p, "gpu": g, "t0": time.time()}; last_launch[g] = time.time()
                fm[g] -= need; log(f"LAUNCH {m} seed {s} on GPU {g} (free was {fm[g]+need:.0f} MB, est {need:.0f} MB) pid {p.pid}")
                break
    st = {"time": time.strftime("%F %T"), "stop_file": stop, "done": [f"{m}/{s}" for m, s in queue if done(m, s)],
          "running": {f"{k[0]}/{k[1]}": {"gpu": j["gpu"], "pid": j["proc"].pid, "min": round((time.time() - j["t0"]) / 60, 1)} for k, j in running.items()},
          "pending": [f"{m}/{s}" for m, s in pending], "fails": {f"{k[0]}/{k[1]}": v for k, v in fails.items()},
          "gpu_free_mb": free_mb()}
    json.dump(st, open(f"{ROOT}/logs/scheduler_status.json", "w"), indent=1)
    if stop and not running: log("STOP file present and nothing running; exiting"); break
    time.sleep(a.poll)
