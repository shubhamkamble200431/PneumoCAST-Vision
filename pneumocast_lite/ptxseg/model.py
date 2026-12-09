"""PneumoCAST-Lite.

Components (each can be switched off in the config for ablation studies):
  1. Pretrained hierarchical encoder (any timm backbone, default SE-ResNeXt50).
  2. Global Context Transformer (GCT) bottleneck with convolutional positional
     encoding, so every location can see the whole thorax (both lungs,
     apices, costophrenic angles) before decoding.
  3. Attention-gated residual decoder with scSE recalibration.
  4. Deep supervision heads on every decoder stage.
  5. Boundary-Aware Refinement (BAR) head: predicts the pneumothorax border
     (the visceral pleural line) and feeds it into the final mask head.
  6. Image-level presence head used for Classification-Gated Inference (CGI).
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, act=True):
        layers = [nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class SCSE(nn.Module):
    """Concurrent spatial and channel squeeze-and-excitation."""

    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(4, ch // reduction)
        self.cse = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1),
                                 nn.ReLU(inplace=True), nn.Conv2d(mid, ch, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, use_scse=True):
        super().__init__()
        self.c1 = ConvBNAct(cin, cout, 3)
        self.c2 = ConvBNAct(cout, cout, 3, act=False)
        self.short = nn.Identity() if cin == cout else ConvBNAct(cin, cout, 1, act=False)
        self.act = nn.ReLU(inplace=True)
        self.scse = SCSE(cout) if use_scse else nn.Identity()

    def forward(self, x):
        y = self.act(self.c2(self.c1(x)) + self.short(x))
        return self.scse(y)


class AttentionGate(nn.Module):
    """Additive attention gate on the skip connection."""

    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.wg = ConvBNAct(g_ch, inter_ch, 1, act=False)
        self.wx = ConvBNAct(x_ch, inter_ch, 1, act=False)
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, g, x):
        a = self.psi(self.wg(g) + self.wx(x))
        return x * a


class GlobalContextTransformer(nn.Module):
    """Transformer layers over the bottleneck feature map.

    A depthwise convolution gives a resolution independent positional
    encoding, so the block works at any input size. The output is added
    back with a learnable scale (initialised small) to keep the pretrained
    encoder features intact at the start of training.
    """

    def __init__(self, ch, dim=256, depth=2, heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.inp = nn.Conv2d(ch, dim, 1)
        self.pos = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                                           dim_feedforward=int(dim * mlp_ratio),
                                           dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.out = nn.Conv2d(dim, ch, 1)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        b, c, h, w = x.shape
        t = self.inp(x)
        t = t + self.pos(t)
        t = t.flatten(2).transpose(1, 2)          # B, HW, D
        t = self.encoder(t)
        t = t.transpose(1, 2).reshape(b, -1, h, w)
        return x + self.gamma * self.out(t)


class DecoderStage(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_attention=True, use_scse=True):
        super().__init__()
        self.gate = AttentionGate(in_ch, skip_ch, max(16, skip_ch // 2)) if (use_attention and skip_ch > 0) else None
        self.block = ResBlock(in_ch + skip_ch, out_ch, use_scse)

    def forward(self, x, skip=None):
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            if self.gate is not None:
                skip = self.gate(x, skip)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.block(x)


class PneumoCASTLiteNet(nn.Module):
    def __init__(self, encoder_name="seresnext50_32x4d.racm_in1k", pretrained=True,
                 decoder_channels=(256, 128, 64, 32, 16), use_gct=True, gct_dim=256,
                 gct_depth=2, gct_heads=8, use_attention=True, use_scse=True,
                 use_boundary=True, use_cls_head=True, deep_supervision=True, dropout=0.1):
        super().__init__()
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained,
                                         features_only=True, in_chans=3)
        enc_ch = list(self.encoder.feature_info.channels())
        reductions = list(self.encoder.feature_info.reduction())
        self.use_boundary = use_boundary
        self.use_cls_head = use_cls_head
        self.deep_supervision = deep_supervision

        deep_ch = enc_ch[-1]
        self.gct = GlobalContextTransformer(deep_ch, gct_dim, gct_depth, gct_heads, dropout=dropout) if use_gct else nn.Identity()

        # image-level presence head (CGI)
        if use_cls_head:
            self.cls_head = nn.Sequential(nn.Linear(deep_ch * 2, 256), nn.ReLU(inplace=True),
                                          nn.Dropout(0.3), nn.Linear(256, 1))

        # decoder: one stage per skip feature, then plain upsampling stages
        skips = enc_ch[:-1][::-1]                          # deep to shallow
        n_up_extra = int(round(math.log2(reductions[0])))  # stride of shallowest skip
        n_stages = len(skips) + n_up_extra
        dec_ch = list(decoder_channels)
        while len(dec_ch) < n_stages:
            dec_ch.append(max(16, dec_ch[-1] // 2))
        dec_ch = dec_ch[:n_stages]
        self.stages = nn.ModuleList()
        cin = deep_ch
        for i in range(n_stages):
            sk = skips[i] if i < len(skips) else 0
            self.stages.append(DecoderStage(cin, sk, dec_ch[i], use_attention, use_scse))
            cin = dec_ch[i]
        self.n_skips = len(skips)

        # deep supervision heads (all but the last stage)
        if deep_supervision:
            self.aux_heads = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in dec_ch[:-1]])

        final_ch = dec_ch[-1]
        if use_boundary:
            self.boundary_feat = nn.Sequential(ConvBNAct(final_ch, 16, 3), ConvBNAct(16, 16, 3))
            self.boundary_out = nn.Conv2d(16, 1, 1)
            head_in = final_ch + 16 + 1
        else:
            head_in = final_ch
        self.seg_head = nn.Sequential(ConvBNAct(head_in, final_ch, 3), nn.Conv2d(final_ch, 1, 1))
        self._init_heads()

    def _init_heads(self):
        # start with a low positive prior (pneumothorax pixels are rare)
        prior = -4.0
        nn.init.constant_(self.seg_head[-1].bias, prior)
        if self.deep_supervision:
            for h in self.aux_heads:
                nn.init.constant_(h.bias, prior)
        if self.use_boundary:
            nn.init.constant_(self.boundary_out.bias, prior)

    def forward(self, x):
        size = x.shape[-2:]
        feats = self.encoder(x)
        deep = self.gct(feats[-1])
        out = {}
        if self.use_cls_head:
            pooled = torch.cat([F.adaptive_avg_pool2d(deep, 1).flatten(1),
                                F.adaptive_max_pool2d(deep, 1).flatten(1)], dim=1)
            out["cls"] = self.cls_head(pooled).squeeze(1)
        skips = feats[:-1][::-1]
        y = deep
        aux = []
        for i, stage in enumerate(self.stages):
            y = stage(y, skips[i] if i < self.n_skips else None)
            if self.deep_supervision and i < len(self.stages) - 1:
                aux.append(self.aux_heads[i](y))
        if y.shape[-2:] != size:
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
        if self.use_boundary:
            bf = self.boundary_feat(y)
            b = self.boundary_out(bf)
            out["boundary"] = b
            y = torch.cat([y, bf, torch.sigmoid(b)], dim=1)
        out["seg"] = self.seg_head(y)
        if self.deep_supervision:
            out["aux"] = aux
        return out


def build_model(model_cfg, pretrained_override=None):
    cfg = dict(model_cfg)
    pretrained = cfg.pop("pretrained", True)
    if pretrained_override is not None:
        pretrained = pretrained_override
    name = cfg.pop("encoder", "seresnext50_32x4d.racm_in1k")
    return PneumoCASTLiteNet(encoder_name=name, pretrained=pretrained,
                       decoder_channels=tuple(cfg.get("decoder_channels", (256, 128, 64, 32, 16))),
                       use_gct=cfg.get("use_gct", True), gct_dim=cfg.get("gct_dim", 256),
                       gct_depth=cfg.get("gct_depth", 2), gct_heads=cfg.get("gct_heads", 8),
                       use_attention=cfg.get("use_attention", True), use_scse=cfg.get("use_scse", True),
                       use_boundary=cfg.get("use_boundary", True), use_cls_head=cfg.get("use_cls_head", True),
                       deep_supervision=cfg.get("deep_supervision", True), dropout=cfg.get("dropout", 0.1))
