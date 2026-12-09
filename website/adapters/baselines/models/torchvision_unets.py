"""U-Nets on ImageNet-pretrained torchvision encoders (ResNet-50, EfficientNet-B4). Return raw logits at input resolution."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, efficientnet_b4


class UpBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 2, 2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_c + skip_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        enc = resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)  # /2, 64
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4  # 256/4, 512/8, 1024/16, 2048/32
        self.u4, self.u3 = UpBlock(2048, 1024, 512), UpBlock(512, 512, 256)
        self.u2, self.u1 = UpBlock(256, 256, 128), UpBlock(128, 64, 64)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        size = x.shape[2:]
        x0 = self.stem(x); x1 = self.l1(self.pool(x0)); x2 = self.l2(x1); x3 = self.l3(x2); x4 = self.l4(x3)
        d = self.u1(self.u2(self.u3(self.u4(x4, x3), x2), x1), x0)
        return F.interpolate(self.out(d), size, mode="bilinear", align_corners=False)


class UNetEfficientNetB4(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        f = efficientnet_b4(weights="IMAGENET1K_V1" if pretrained else None).features
        self.s0 = f[0]          # /2, 48
        self.s1 = f[1:3]        # /4, 32
        self.s2 = f[3]          # /8, 56
        self.s3 = f[4:6]        # /16, 160
        self.s4 = f[6:9]        # /32, 1792
        self.u4, self.u3 = UpBlock(1792, 160, 512), UpBlock(512, 56, 256)
        self.u2, self.u1 = UpBlock(256, 32, 128), UpBlock(128, 48, 64)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        size = x.shape[2:]
        x0 = self.s0(x); x1 = self.s1(x0); x2 = self.s2(x1); x3 = self.s3(x2); x4 = self.s4(x3)
        d = self.u1(self.u2(self.u3(self.u4(x4, x3), x2), x1), x0)
        return F.interpolate(self.out(d), size, mode="bilinear", align_corners=False)
