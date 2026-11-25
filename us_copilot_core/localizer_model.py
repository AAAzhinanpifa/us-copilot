"""轻量乳腺超声免提示定位网络；core 只依赖 torch，不依赖 scripts/适配器。"""
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small


class Localizer(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None).features
        old = backbone[0][0]
        backbone[0][0] = nn.Conv2d(1, old.out_channels, old.kernel_size,
                                  old.stride, old.padding, bias=False)
        self.stem = backbone[:4]
        self.enc = backbone[4:]
        self.up1 = nn.Sequential(nn.ConvTranspose2d(576, 48, 4, 2, 1), nn.BatchNorm2d(48), nn.ReLU())
        self.up2 = nn.Sequential(nn.ConvTranspose2d(72, 24, 4, 2, 1), nn.BatchNorm2d(24), nn.ReLU())
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        a = self.stem(x)
        b = self.enc(a)
        u = self.up1(b)
        u = nn.functional.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False)
        u = self.up2(torch.cat([u, a], dim=1))
        u = nn.functional.interpolate(u, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(u).squeeze(1)
