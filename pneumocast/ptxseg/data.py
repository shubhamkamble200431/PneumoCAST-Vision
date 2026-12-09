"""Dataset, augmentation, multi-view intensity encoding and balanced sampler.

Augmentations are written with OpenCV + NumPy only, so there is no dependency
on a specific Albumentations version (a common source of crashes).
"""
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

cv2.setNumThreads(0)


# --------------------------------------------------------------------------
# Multi-View Intensity Encoding (MVIE)
#   channel 0: the radiograph itself
#   channel 1: CLAHE (local contrast, makes faint pleural lines visible)
#   channel 2: high-pass "pleural line" map (image minus a large blur)
# --------------------------------------------------------------------------
def make_views(gray, multi_view=True, clahe_clip=2.0, clahe_grid=8, hp_sigma_frac=1 / 64):
    g = gray.astype(np.float32) / 255.0
    if not multi_view:
        stack = np.stack([g, g, g], axis=0)
    else:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
        c = clahe.apply(gray).astype(np.float32) / 255.0
        sigma = max(1.0, gray.shape[0] * hp_sigma_frac)
        blur = cv2.GaussianBlur(g, (0, 0), sigmaX=sigma)
        hp = np.clip((g - blur) * 4.0 + 0.5, 0.0, 1.0)
        stack = np.stack([g, c, hp], axis=0)
    stack = (stack - 0.5) / 0.25
    return stack.astype(np.float32)


def boundary_map(mask, width):
    """Thin band around the mask border (target for the boundary head)."""
    if mask.max() == 0:
        return np.zeros_like(mask, dtype=np.float32)
    k = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(mask, k, iterations=width)
    ero = cv2.erode(mask, k, iterations=width)
    return ((dil - ero) > 0).astype(np.float32)


# --------------------------------------------------------------------------
# Augmentation (geometric ops applied identically to image and mask)
# --------------------------------------------------------------------------
class Augmenter:
    def __init__(self, cfg):
        self.cfg = cfg or {}

    def __call__(self, img, mask, rng):
        c = self.cfg
        h, w = img.shape
        if rng.random() < c.get("hflip_p", 0.5):
            img = img[:, ::-1]
            mask = mask[:, ::-1]
        if rng.random() < c.get("affine_p", 0.8):
            ang = rng.uniform(-c.get("rotate", 10), c.get("rotate", 10))
            sc = rng.uniform(c.get("scale_min", 0.9), c.get("scale_max", 1.15))
            tx = rng.uniform(-c.get("shift", 0.06), c.get("shift", 0.06)) * w
            ty = rng.uniform(-c.get("shift", 0.06), c.get("shift", 0.06)) * h
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
            M[0, 2] += tx
            M[1, 2] += ty
            img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img = np.ascontiguousarray(img).astype(np.float32)
        mask = np.ascontiguousarray(mask)
        if rng.random() < c.get("brightness_contrast_p", 0.5):
            alpha = rng.uniform(1 - c.get("contrast", 0.2), 1 + c.get("contrast", 0.2))
            beta = rng.uniform(-c.get("brightness", 0.1), c.get("brightness", 0.1)) * 255
            img = img * alpha + beta
        if rng.random() < c.get("gamma_p", 0.3):
            gamma = rng.uniform(c.get("gamma_min", 0.7), c.get("gamma_max", 1.5))
            img = 255.0 * np.power(np.clip(img, 0, 255) / 255.0, gamma)
        if rng.random() < c.get("blur_p", 0.1):
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(0.5, 1.2))
        if rng.random() < c.get("noise_p", 0.15):
            img = img + rng.normal(0, rng.uniform(2, 8), img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).astype(np.uint8)
        return img, mask


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class PTXDataset(Dataset):
    """Reads prepared PNG images/masks listed in meta.csv."""

    def __init__(self, df, data_dir, image_size, train=False, aug_cfg=None,
                 multi_view=True, boundary_width=None, seed=0):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.size = int(image_size)
        self.train = train
        self.aug = Augmenter(aug_cfg) if train else None
        self.multi_view = multi_view
        self.bw = boundary_width or max(1, self.size // 256)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _load(self, i):
        row = self.df.iloc[i]
        img = cv2.imread(str(self.data_dir / "images" / row["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.data_dir / "images" / row["file"])
        mask = cv2.imread(str(self.data_dir / "masks" / row["file"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(self.data_dir / "masks" / row["file"])
        if img.shape[0] != self.size or img.shape[1] != self.size:
            interp = cv2.INTER_AREA if img.shape[0] > self.size else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.size, self.size), interpolation=interp)
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.uint8)
        return img, mask

    def __getitem__(self, i):
        img, mask = self._load(i)
        if self.train:
            # np.random is seeded per worker (worker_init_fn) from the run seed
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            img, mask = self.aug(img, mask, rng)
        x = make_views(img, self.multi_view)
        out = {
            "image": torch.from_numpy(x),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "label": torch.tensor(float(mask.max() > 0)),
            "index": torch.tensor(i, dtype=torch.long),
        }
        if self.train:
            out["boundary"] = torch.from_numpy(boundary_map(mask, self.bw))[None]
        return out


# --------------------------------------------------------------------------
# Curriculum balanced sampler: controls the fraction of positive images per
# epoch (high at the start, then decays towards the natural prevalence).
# --------------------------------------------------------------------------
class BalancedSampler(Sampler):
    def __init__(self, labels, num_samples=None, pos_frac=0.5, seed=0):
        labels = np.asarray(labels).astype(int)
        self.pos = np.where(labels == 1)[0]
        self.neg = np.where(labels == 0)[0]
        self.num_samples = int(num_samples or len(labels))
        self.pos_frac = pos_frac
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch, pos_frac=None):
        self.epoch = epoch
        if pos_frac is not None:
            self.pos_frac = float(pos_frac)

    @staticmethod
    def _draw(pool, n, rng):
        if n <= 0 or len(pool) == 0:
            return np.zeros(0, dtype=np.int64)
        reps = int(math.ceil(n / len(pool)))
        idx = np.concatenate([rng.permutation(pool) for _ in range(reps)])
        return idx[:n]

    def __iter__(self):
        rng = np.random.default_rng(self.seed * 1000 + self.epoch)
        n_pos = int(round(self.num_samples * self.pos_frac))
        if len(self.neg) == 0:
            n_pos = self.num_samples
        if len(self.pos) == 0:
            n_pos = 0
        n_neg = self.num_samples - n_pos
        idx = np.concatenate([self._draw(self.pos, n_pos, rng), self._draw(self.neg, n_neg, rng)])
        idx = rng.permutation(idx)
        return iter(idx.tolist())

    def __len__(self):
        return self.num_samples


def pos_frac_for_epoch(epoch, total_epochs, start, end):
    if total_epochs <= 1:
        return end
    t = min(1.0, epoch / max(1, total_epochs - 1))
    return start + (end - start) * t


def load_meta(data_dir, max_per_split=None, seed=0):
    meta_path = Path(data_dir) / "meta.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} not found. Run prepare_data.py first (see the guide).")
    df = pd.read_csv(meta_path)
    if max_per_split:
        parts = []
        for split, g in df.groupby("split"):
            pos = g[g.has_pneumo == 1]
            neg = g[g.has_pneumo == 0]
            n_pos = min(len(pos), max(1, max_per_split // 2))
            n_neg = min(len(neg), max_per_split - n_pos)
            parts.append(pos.sample(n_pos, random_state=seed))
            parts.append(neg.sample(n_neg, random_state=seed))
        df = pd.concat(parts).reset_index(drop=True)
    return df
