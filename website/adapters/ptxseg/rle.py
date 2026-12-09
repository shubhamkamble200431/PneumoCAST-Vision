"""Run length encoding helpers for the SIIM-ACR pneumothorax labels.

The SIIM-ACR CSV files (stage_2_train.csv, train-rle.csv) use a *relative*
RLE: every "start" value is the gap measured from the end of the previous
run, and pixels are counted in column-major order (down the columns first).
An image without pneumothorax is written as "-1".
"""
import numpy as np


def rle_decode(rle, height, width):
    """Decode one SIIM relative RLE string into a uint8 mask (0 or 1)."""
    flat = np.zeros(height * width, dtype=np.uint8)
    if rle is None:
        return flat.reshape(height, width)
    rle = str(rle).strip()
    if rle in ("", "-1", "nan"):
        return flat.reshape(height, width)
    values = np.asarray([int(v) for v in rle.split()], dtype=np.int64)
    starts, lengths = values[0::2], values[1::2]
    pos = 0
    for start, length in zip(starts, lengths):
        pos += start
        flat[pos:pos + length] = 1
        pos += length
    # column-major order: reshape as (width, height) and transpose
    return flat.reshape(width, height).T.copy()


def rle_decode_many(rles, height, width):
    """Union of several RLE strings (one image can have several rows)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for r in rles:
        mask |= rle_decode(r, height, width)
    return mask


def rle_encode(mask):
    """Encode a binary mask into the SIIM relative RLE ("-1" when empty)."""
    flat = (np.asarray(mask) > 0).T.flatten().astype(np.uint8)  # column-major
    if flat.sum() == 0:
        return "-1"
    padded = np.concatenate([[0], flat, [0]])
    changes = np.where(padded[1:] != padded[:-1])[0]
    run_starts, run_ends = changes[0::2], changes[1::2]
    out = []
    prev_end = 0
    for s, e in zip(run_starts, run_ends):
        out.append(str(int(s - prev_end)))
        out.append(str(int(e - s)))
        prev_end = e
    return " ".join(out)
