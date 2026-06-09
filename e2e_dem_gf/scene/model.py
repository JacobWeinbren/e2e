"""Two-level-fusion terrain-scene recognition network (after Qin et al.).

A weight-shared CNN branch encodes each rotated view (C-channel multimodal
raster) to a feature vector. The views are then fused two ways:
  * feature-level : concatenate view features -> MLP -> logit_f
  * decision-level: average the per-view logits        -> logit_d
final logit = logit_f + logit_d. Small ResNet-style branch; BatchNorm is fine
here (plain classification, unlike the GAN discriminator).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ci, co, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.sc = (nn.Sequential(nn.Conv2d(ci, co, 1, stride, bias=False),
                                 nn.BatchNorm2d(co))
                   if stride != 1 or ci != co else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return F.relu(h + self.sc(x))


class Branch(nn.Module):
    def __init__(self, in_ch, feat_dim=256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 32, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(32), nn.ReLU())
        self.layers = nn.Sequential(
            ResBlock(32, 64, 2), ResBlock(64, 64),
            ResBlock(64, 128, 2), ResBlock(128, 128),
            ResBlock(128, feat_dim, 2), ResBlock(feat_dim, feat_dim))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.pool(x).flatten(1)                  # (B, feat_dim)


class TLFNet(nn.Module):
    def __init__(self, in_ch=5, num_classes=4, n_views=3, feat_dim=256):
        super().__init__()
        self.n_views = n_views
        self.branch = Branch(in_ch, feat_dim)           # shared across views
        self.view_head = nn.Linear(feat_dim, num_classes)
        self.fuse_head = nn.Sequential(
            nn.Linear(feat_dim * n_views, feat_dim), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(feat_dim, num_classes))

    def forward(self, x):                               # x (B,V,C,S,S)
        feats = [self.branch(x[:, v]) for v in range(self.n_views)]
        view_logits = torch.stack([self.view_head(f) for f in feats], 1)
        logit_d = view_logits.mean(1)                   # decision-level
        logit_f = self.fuse_head(torch.cat(feats, 1))   # feature-level
        return logit_f + logit_d, {"logit_f": logit_f, "logit_d": logit_d}
