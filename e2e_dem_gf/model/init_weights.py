"""pix2pix / DCGAN weight initialization (reference [49] in the paper).

train.lua weights_init:
    Convolution weights ~ Normal(0, 0.02), bias = 0
    BatchNorm weight ~ Normal(1.0, 0.02), bias = 0
We extend the conv rule to ConvTranspose and Linear (same family), and apply
the BatchNorm rule to GroupNorm (the generator uses GroupNorm in its ResBlocks).
This matches the initialization the paper inherits from pix2pix and is essential
for stable GAN training -- PyTorch's default (Kaiming) conv init is much larger
and causes early optimizer overshoot.
"""
from __future__ import annotations
import torch.nn as nn


def weights_init(m: nn.Module):
    cls = m.__class__.__name__
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Conv1d, nn.Linear)):
        if m.weight is not None:
            nn.init.normal_(m.weight, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        if getattr(m, "weight", None) is not None:
            nn.init.normal_(m.weight, 1.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.zeros_(m.bias)


def apply_pix2pix_init(*modules):
    for mod in modules:
        if mod is not None:
            mod.apply(weights_init)
