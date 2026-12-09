"""PTXSegNet: attention-residual U-Net with deep supervision (trained from scratch; no public pretrained weights exist).
Returns raw logits. In training mode with deep supervision returns (main_logits, [aux_logits...])."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c))
        self.skip = nn.Identity() if in_c == out_c else nn.Sequential(nn.Conv2d(in_c, out_c, 1), nn.BatchNorm2d(out_c))
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class AttentionGate(nn.Module):
    def __init__(self, fg, fl, fint):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(fg, fint, 1), nn.BatchNorm2d(fint))
        self.wx = nn.Sequential(nn.Conv2d(fl, fint, 1), nn.BatchNorm2d(fint))
        self.psi = nn.Sequential(nn.Conv2d(fint, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.wg(g) + self.wx(x)))


class PTXSegNet(nn.Module):
    def __init__(self, in_ch=1, base=(64, 128, 256, 512, 1024), deep_supervision=True):
        super().__init__()
        c = base
        self.enc1, self.enc2 = ResidualBlock(in_ch, c[0]), ResidualBlock(c[0], c[1])
        self.enc3, self.enc4 = ResidualBlock(c[1], c[2]), ResidualBlock(c[2], c[3])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResidualBlock(c[3], c[4])
        self.up4, self.dec4 = nn.ConvTranspose2d(c[4], c[3], 2, 2), ResidualBlock(c[4], c[3])
        self.up3, self.dec3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), ResidualBlock(c[3], c[2])
        self.up2, self.dec2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), ResidualBlock(c[2], c[1])
        self.up1, self.dec1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), ResidualBlock(c[1], c[0])
        self.att4, self.att3 = AttentionGate(c[3], c[3], c[3] // 2), AttentionGate(c[2], c[2], c[2] // 2)
        self.att2, self.att1 = AttentionGate(c[1], c[1], c[1] // 2), AttentionGate(c[0], c[0], c[0] // 2)
        self.out = nn.Conv2d(c[0], 1, 1)
        self.ds = deep_supervision
        if deep_supervision:
            self.dsv4, self.dsv3 = nn.Conv2d(c[3], 1, 1), nn.Conv2d(c[2], 1, 1)
            self.dsv2, self.dsv1 = nn.Conv2d(c[1], 1, 1), nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.up4(b); d4 = self.dec4(torch.cat([d4, self.att4(d4, e4)], 1))
        d3 = self.up3(d4); d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], 1))
        d2 = self.up2(d3); d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], 1))
        d1 = self.up1(d2); d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], 1))
        out = self.out(d1)
        if self.ds and self.training:
            sz = out.shape[2:]
            aux = [F.interpolate(self.dsv4(d4), sz, mode="bilinear", align_corners=False),
                   F.interpolate(self.dsv3(d3), sz, mode="bilinear", align_corners=False),
                   F.interpolate(self.dsv2(d2), sz, mode="bilinear", align_corners=False),
                   self.dsv1(d1)]
            return out, aux
        return out
