"""Composite loss for PneumoCAST-Lite.

L = L_seg(final) + w_ds * sum_i a_i * L_seg(aux_i) + w_b * L_boundary + w_c * L_cls
L_seg = BCE + soft Dice (Dice computed over the whole batch, which is stable
when many images in the batch have empty masks).
"""
import torch
import torch.nn.functional as F


def soft_dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    return 1.0 - (2.0 * inter + eps) / (p.sum() + target.sum() + eps)


def seg_loss(logits, target, bce_w=1.0, dice_w=1.0, pos_weight=None):
    logits = logits.float()
    if logits.shape[-2:] != target.shape[-2:]:
        logits = F.interpolate(logits, size=target.shape[-2:], mode="bilinear", align_corners=False)
    pw = None if pos_weight is None else torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    return bce_w * bce + dice_w * soft_dice_loss(logits, target)


class PTXLoss:
    def __init__(self, cfg):
        self.bce_w = cfg.get("bce_weight", 1.0)
        self.dice_w = cfg.get("dice_weight", 1.0)
        self.pos_weight = cfg.get("pixel_pos_weight", None)
        self.ds_w = cfg.get("deep_supervision_weight", 0.4)
        self.ds_scales = cfg.get("deep_supervision_scales", [0.4, 0.3, 0.2, 0.1])
        self.b_w = cfg.get("boundary_weight", 0.3)
        self.b_pos = cfg.get("boundary_pos_weight", 5.0)
        self.c_w = cfg.get("cls_weight", 0.3)

    def __call__(self, out, batch):
        mask = batch["mask"]
        parts = {}
        total = seg_loss(out["seg"], mask, self.bce_w, self.dice_w, self.pos_weight)
        parts["seg"] = total.detach()
        if "aux" in out and self.ds_w > 0:
            aux_total = 0.0
            aux_list = out["aux"][::-1]  # finest first
            for i, a in enumerate(aux_list):
                s = self.ds_scales[i] if i < len(self.ds_scales) else self.ds_scales[-1] * 0.5
                aux_total = aux_total + s * seg_loss(a, mask, self.bce_w, self.dice_w, self.pos_weight)
            total = total + self.ds_w * aux_total
            parts["aux"] = aux_total.detach() if torch.is_tensor(aux_total) else torch.tensor(aux_total)
        if "boundary" in out and "boundary" in batch and self.b_w > 0:
            b = out["boundary"].float()
            lb = F.binary_cross_entropy_with_logits(
                b, batch["boundary"], pos_weight=torch.tensor(self.b_pos, device=b.device))
            total = total + self.b_w * lb
            parts["boundary"] = lb.detach()
        if "cls" in out and self.c_w > 0:
            lc = F.binary_cross_entropy_with_logits(out["cls"].float(), batch["label"])
            total = total + self.c_w * lc
            parts["cls"] = lc.detach()
        parts["total"] = total.detach()
        return total, parts
