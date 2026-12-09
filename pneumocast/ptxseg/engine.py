"""Training loop pieces and (ensemble + TTA) inference."""

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .metrics import StreamingValMetrics
from .utils import autocast_ctx


def move(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, ema, device,
                    amp_dtype, grad_accum=1, clip_grad=1.0, epoch=0, log_every=50, log=print):
    model.train()
    sums, count = {}, 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc=f"train {epoch}", leave=False, dynamic_ncols=True)
    n_steps = len(loader)
    nan_batches = 0
    for it, batch in enumerate(pbar):
        batch = move(batch, device)
        with autocast_ctx(device, amp_dtype):
            out = model(batch["image"])
        loss, parts = criterion(out, batch)
        if not torch.isfinite(loss):
            nan_batches += 1
            optimizer.zero_grad(set_to_none=True)
            if nan_batches > 20:
                raise RuntimeError("Loss is NaN/Inf for more than 20 batches. Try amp: fp16 -> bf16 or false, or a lower lr.")
            continue
        scaler.scale(loss / grad_accum).backward()
        if (it + 1) % grad_accum == 0 or (it + 1) == n_steps:
            if clip_grad and clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        count += 1
        if (it + 1) % log_every == 0:
            pbar.set_postfix(loss=f"{sums['total'] / count:.4f}", lr=f"{optimizer.param_groups[-1]['lr']:.2e}")
    return {k: v / max(1, count) for k, v in sums.items()}


@torch.no_grad()
def forward_probs(models, images, device, amp_dtype, tta=True):
    """Average sigmoid outputs over models and (optionally) horizontal flip TTA.
    Returns (seg_prob [B,H,W] float32, cls_prob [B] or None)."""
    seg_acc, cls_acc, n, n_cls = None, None, 0, 0
    views = [False, True] if tta else [False]
    for m in models:
        for flip in views:
            x = torch.flip(images, dims=[3]) if flip else images
            with autocast_ctx(device, amp_dtype):
                out = m(x)
            s = torch.sigmoid(out["seg"].float())
            if flip:
                s = torch.flip(s, dims=[3])
            seg_acc = s if seg_acc is None else seg_acc + s
            n += 1
            if "cls" in out:
                c = torch.sigmoid(out["cls"].float())
                cls_acc = c if cls_acc is None else cls_acc + c
                n_cls += 1
    seg = (seg_acc / n)[:, 0]
    cls = (cls_acc / n_cls) if cls_acc is not None else None
    return seg, cls


def _max_prob(seg):
    # smoothed maximum: 3x3 average pooling before max removes single-pixel spikes
    sm = F.avg_pool2d(seg[:, None], 3, stride=1, padding=1)[:, 0]
    return sm.flatten(1).max(dim=1).values


@torch.no_grad()
def validate_streaming(models, loader, device, amp_dtype, tta=False, desc="val"):
    for m in models:
        m.eval()
    sm = StreamingValMetrics()
    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        seg, cls = forward_probs(models, images, device, amp_dtype, tta)
        mx = _max_prob(seg)
        gate = cls if cls is not None else mx
        seg_np = seg.cpu().numpy()
        gate_np = gate.cpu().numpy()
        gts = batch["mask"][:, 0].numpy() > 0.5
        for i in range(len(seg_np)):
            sm.update(seg_np[i], gts[i], float(gate_np[i]))
    return sm.compute()


@torch.no_grad()
def predict_collect(models, loader, device, amp_dtype, tta=True, desc="predict"):
    """Collect uint8 probability maps, boolean GTs and image-level scores."""
    for m in models:
        m.eval()
    probs, gts, cls_list, max_list, idx_list = [], [], [], [], []
    has_cls = True
    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        seg, cls = forward_probs(models, images, device, amp_dtype, tta)
        mx = _max_prob(seg)
        seg_u8 = (seg.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
        probs.extend(list(seg_u8))
        gts.extend(list(batch["mask"][:, 0].numpy() > 0.5))
        max_list.append(mx.cpu().numpy())
        if cls is None:
            has_cls = False
        else:
            cls_list.append(cls.cpu().numpy())
        idx_list.append(batch["index"].numpy())
    cls_probs = np.concatenate(cls_list) if (has_cls and cls_list) else None
    return {"probs": probs, "gts": gts, "cls_probs": cls_probs,
            "max_probs": np.concatenate(max_list), "index": np.concatenate(idx_list)}
