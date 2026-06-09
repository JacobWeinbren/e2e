"""Elevation Self-Interpolation Attention (ESIA) — Eqs. (2)-(5) of Xu et al.

Global self-attention over spatial tokens that does double duty:
  * AttnScore @ V  : ordinary feature mixing  (Eq. 5, first term)
  * AttnScore @ X  : interpolates a COARSE DEM directly from the (resized)
                     depth map, where each output pixel is a weighted
                     average of input depth pixels with far weights -> 0
                     (Eqs. 3-4).
Returns the updated feature map and the coarse DEM at this scale.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESIA(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)          # Fig.4: LayerNorm BEFORE Q/K/V
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)

    def forward(self, feat: torch.Tensor, depth: torch.Tensor):
        """feat: (B,C,h,w) feature map at this scale.
        depth: (B,1,H,W) full-res normalised depth map (resized internally).
        returns (feat_out (B,C,h,w), y_coarse (B,1,h,w))."""
        B, C, h, w = feat.shape
        x = feat.flatten(2).transpose(1, 2)                 # (B, hw, C)
        xn = self.norm(x)                                   # LayerNorm (Fig.4)
        q, k, v = self.q(xn), self.k(xn), self.v(xn)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)  # (B,hw,hw)
        # interpolate coarse DEM from the resized depth map (Eq. 4)
        xr = F.interpolate(depth, size=(h, w), mode="bilinear",
                           align_corners=False)
        xr = xr.flatten(2).transpose(1, 2)                  # (B, hw, 1)
        y_coarse = attn @ xr                                # (B, hw, 1)
        feat_out = attn @ v + y_coarse                      # (B, hw, C) (Eq. 5)
        feat_out = feat_out.transpose(1, 2).reshape(B, C, h, w)
        y_coarse = y_coarse.transpose(1, 2).reshape(B, 1, h, w)
        return feat_out, y_coarse
