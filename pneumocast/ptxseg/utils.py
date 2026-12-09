"""Small helpers: config handling, seeding, logging, EMA, AMP."""
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def apply_overrides(cfg, overrides):
    """Apply overrides of the form section.key=value (value parsed by YAML)."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like section.key=value")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = _parse_value(value)
    return cfg


def _parse_value(value):
    v = yaml.safe_load(value)
    if isinstance(v, str):  # YAML reads "1e-3" as text; convert numbers anyway
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    return v


def save_yaml(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def worker_init_fn(worker_id):
    """Give every DataLoader worker its own numpy/random seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
class Logger:
    def __init__(self, path=None):
        self.path = path
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


# --------------------------------------------------------------------------
# Device and mixed precision
# --------------------------------------------------------------------------
def get_device(pref="auto"):
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "cuda":
        print("WARNING: CUDA requested but not available, falling back to CPU.")
    return torch.device("cpu")


def get_amp_dtype(device, amp_cfg):
    """Return the autocast dtype, or None when AMP is disabled."""
    if device.type != "cuda" or str(amp_cfg).lower() in ("false", "none", "off", "0"):
        return None
    amp_cfg = str(amp_cfg).lower()
    if amp_cfg == "bf16":
        return torch.bfloat16
    if amp_cfg == "fp16":
        return torch.float16
    # auto
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class autocast_ctx:
    """Autocast context that is a no-op when dtype is None."""

    def __init__(self, device, dtype):
        self.device = device
        self.dtype = dtype
        self.ctx = None

    def __enter__(self):
        if self.dtype is not None:
            self.ctx = torch.autocast(device_type=self.device.type, dtype=self.dtype)
            return self.ctx.__enter__()
        return None

    def __exit__(self, *args):
        if self.ctx is not None:
            return self.ctx.__exit__(*args)
        return False


# --------------------------------------------------------------------------
# Exponential moving average of weights
# --------------------------------------------------------------------------
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self):
        return {"ema": self.ema.state_dict(), "updates": self.updates, "decay": self.decay}

    def load_state_dict(self, sd):
        self.ema.load_state_dict(sd["ema"])
        self.updates = sd.get("updates", 0)
        self.decay = sd.get("decay", self.decay)


# --------------------------------------------------------------------------
# Learning-rate schedule: linear warmup then cosine decay (per step)
# --------------------------------------------------------------------------
def warmup_cosine_lambda(total_steps, warmup_steps, min_ratio):
    def fn(step):
        if warmup_steps > 0 and step < warmup_steps:
            return 0.01 + 0.99 * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return fn


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def python_info():
    return f"Python {sys.version.split()[0]}, torch {torch.__version__}"


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def enter_project_root():
    """All relative paths in the configs are relative to the project folder.
    Call this AFTER converting user supplied paths to absolute paths."""
    os.chdir(PROJECT_ROOT)


def abspath(p):
    """Absolute path; a relative path that does not exist in the current
    folder but exists inside the project folder is taken from the project."""
    if p is None:
        return None
    q = Path(p).expanduser()
    if q.is_absolute():
        return str(q)
    if not q.exists() and (PROJECT_ROOT / q).exists():
        return str((PROJECT_ROOT / q).resolve())
    return str(q.resolve())
