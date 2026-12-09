"""U-Net with ImageNet(NoisyStudent)-pretrained timm EfficientNet-B0 encoder (1-channel input). Returns raw logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.up = nn.ConvTranspose2d(i, i, 2, stride=2)
        self.conv = ConvBlock(i + skip, o)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], 1))


class UNetEffNetB0(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.encoder = timm.create_model("tf_efficientnet_b0_ns", features_only=True, out_indices=(0, 1, 2, 3, 4),
                                         pretrained=pretrained, in_chans=1)
        ch = self.encoder.feature_info.channels()
        self.center = ConvBlock(ch[-1], 512)
        self.dec4, self.dec3 = UpBlock(512, ch[-2], 256), UpBlock(256, ch[-3], 128)
        self.dec2, self.dec1 = UpBlock(128, ch[-4], 64), UpBlock(64, ch[-5], 32)
        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        size = x.shape[2:]
        x0, x1, x2, x3, x4 = self.encoder(x)
        d = self.dec1(self.dec2(self.dec3(self.dec4(self.center(x4), x3), x2), x1), x0)
        return F.interpolate(self.final(d), size, mode="bilinear", align_corners=False)
