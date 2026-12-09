"""Dataset cache + batching. Raw PNGs are resized once into uint8 .npy arrays (memory-mapped, shared page cache across jobs)."""
import glob, os, threading, queue
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cache")


def _pair_paths(raw_root, split):
    """Flat layout: raw_root/png_images/<n>_<train|test>_<label>_.png with identical file names in png_masks/."""
    imgs = sorted(f for f in os.listdir(os.path.join(raw_root, "png_images")) if f"_{split}_" in f)
    pairs = [(os.path.join(raw_root, "png_images", f), os.path.join(raw_root, "png_masks", f)) for f in imgs]
    assert pairs and all(os.path.exists(m) for _, m in pairs), "missing masks"
    return pairs


def _load(pair, size):
    ip, mp = pair
    img = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_NEAREST)
    return img, (msk > 127).astype(np.uint8)


def build_cache(raw_root, sizes=(512, 256), workers=32):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(CACHE, exist_ok=True)
    for split in ("train", "test"):
        pairs = _pair_paths(raw_root, split)
        print(split, len(pairs), flush=True)
        for s in sizes:
            with ThreadPoolExecutor(workers) as ex:
                out = list(ex.map(lambda p: _load(p, s), pairs))
            np.save(os.path.join(CACHE, f"{split}_{s}_x.npy.tmp.npy"), np.stack([o[0] for o in out]))
            np.save(os.path.join(CACHE, f"{split}_{s}_y.npy.tmp.npy"), np.stack([o[1] for o in out]))
            for k in "xy":
                os.replace(os.path.join(CACHE, f"{split}_{s}_{k}.npy.tmp.npy"), os.path.join(CACHE, f"{split}_{s}_{k}.npy"))
        with open(os.path.join(CACHE, f"{split}_files.txt"), "w") as f:
            f.write("\n".join(os.path.basename(p[0]) for p in pairs))


def load_split(split, size):
    x = np.load(os.path.join(CACHE, f"{split}_{size}_x.npy"), mmap_mode="r")
    y = np.load(os.path.join(CACHE, f"{split}_{size}_y.npy"), mmap_mode="r")
    files = open(os.path.join(CACHE, f"{split}_files.txt")).read().split("\n")
    return x, y, files


def train_val_indices(y, val_fraction, seed):
    """Stratified (positive / negative mask) train/val split of the train folder; depends on seed."""
    pos = np.asarray(y.reshape(len(y), -1).max(1)) > 0
    rng = np.random.RandomState(seed)
    val = []
    for grp in (np.where(pos)[0], np.where(~pos)[0]):
        g = rng.permutation(grp); val.extend(g[: int(round(len(g) * val_fraction))])
    val = np.sort(np.array(val)); tr = np.setdiff1d(np.arange(len(y)), val)
    return tr, val


def batches(x, y, idx, batch_size, shuffle, seed=0, prefetch=4, drop_last=False):
    """Yields (uint8 x, uint8 y) numpy batches; reading happens in a background thread."""
    idx = np.random.RandomState(seed).permutation(idx) if shuffle else np.asarray(idx)
    chunks = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if drop_last and len(chunks[-1]) < batch_size:
        chunks = chunks[:-1]
    q = queue.Queue(prefetch)

    def work():
        for c in chunks:
            c = np.sort(c)
            q.put((np.ascontiguousarray(x[c]), np.ascontiguousarray(y[c])))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            return
        yield item
