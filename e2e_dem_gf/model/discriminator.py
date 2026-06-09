"""PatchGAN-style discriminator (Fig. 2, lower-right) — conv + LeakyReLU,
no BatchNorm, no final sigmoid (hinge loss is applied externally).
(stride, out_ch): (1,64)(2,128)(1,128)(2,256)(1,256)(2,512)(2,512)(1,1)."""
from __future__ import annotations
import torch.nn as nn


class Discriminator(nn.Module):
    def __init__(self, in_ch: int = 1):
        super().__init__()
        specs = [(1, 64), (2, 128), (1, 128), (2, 256),
                 (1, 256), (2, 512), (2, 512), (1, 1)]
        layers, c = [], in_ch
        for i, (s, oc) in enumerate(specs):
            layers.append(nn.Conv2d(c, oc, 4, stride=s, padding=1))
            if i < len(specs) - 1:
                layers.append(nn.LeakyReLU(0.2, inplace=True))
            c = oc
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)            # (B,1,h',w') patch logits
