"""Coarse-to-fine GAN generator — faithful to Fig. 4 of Xu et al.

Transcribed block-by-block from the figure. Key faithful features:
  * ResBlock = GroupNorm-Swish-Conv -> GroupNorm-Swish-Conv + identity/proj Add
  * Attention block (LayerNorm -> Linear -> Q/K/V -> softmax -> @V -> +residual)
    sits IN THE ENCODER at the 256-channel / 1-8-resolution stage.
  * ESIA appears twice on the main path: at the 1/16 bottleneck (512 ch) giving
    the first coarse DEM Yc1, and in the decoder at 1/8 (256 ch) giving Yc2.
  * Downsampling via channel-PRESERVING stride-2 Conv after each stage; the
    channel doubling happens in the first ResBlock of the next stage (per Fig. 4).
    UPSAMPLING via bilinear interpolation (paper text), with U-Net skip CONCATENATION.
  * Final Conv2D(32,1) + tanh -> DEM in [-1,1]; renormalised to metres outside.

Resolution path for a 256x256 input:
  256(32) -> 128(64) -> 64(128) -> 32(256, Attention) -> 16(512, ESIA#1 -> Yc1)
  decoder: ->32(256, ESIA#2 -> Yc2) -> 64(128) -> 128(64) -> 256(32) -> head.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .esia import ESIA


def swish(x):
    return x * torch.sigmoid(x)


class ResBlock(nn.Module):
    """GroupNorm-Swish-Conv x2 + (projection) skip — Fig. 4 detail box."""
    def __init__(self, c_in, c_out, groups=32):
        super().__init__()
        # GroupNorm with 32 groups is the DDPM/BigGAN[44]/VQGAN[48] convention for
        # these residual blocks; min() guards channel counts < 32. All generator
        # widths here (32/64/128/256/512) are multiples of 32.
        self.n1 = nn.GroupNorm(min(groups, c_in), c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(min(groups, c_out), c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.c1(swish(self.n1(x)))
        h = self.c2(swish(self.n2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    """Fig. 4 Attention block: Reshape -> LayerNorm -> Linear -> Q/K/V ->
    softmax(QK^T/sqrt d) -> @V -> Add (input residual) -> Reshape."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.scale = dim ** -0.5

    def forward(self, x):
        B, C, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)                    # (B, hw, C)
        tn = self.norm(t)
        q, k, v = self.q(tn), self.k(tn), self.v(tn)
        a = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        o = a @ v                                           # (B, hw, C)
        o = o.transpose(1, 2).reshape(B, C, h, w)
        return x + o                                        # input residual (Add)


def up2x(x):
    """Bilinear upsample by a factor of 2 (paper text)."""
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class Generator(nn.Module):
    def __init__(self, base: int = 32, in_ch: int = 1):
        super().__init__()
        # ---- Encoder ----
        # ---- Encoder (Fig. 4: stride-2 downsample convs are channel-PRESERVING;
        # the channel doubling happens in the FIRST ResBlock of each new stage) ----
        self.stem = nn.Conv2d(in_ch, 32, 3, padding=1)            # 256, 32
        self.e1a = ResBlock(32, 32)
        self.e1b = ResBlock(32, 32)                               # skip s1 @256, 32
        self.d1 = nn.Conv2d(32, 32, 4, stride=2, padding=1)       # ->128, 32 (preserve)
        self.e2a = ResBlock(32, 64)                               # double 32->64
        self.e2b = ResBlock(64, 64)                               # skip s2 @128, 64
        self.d2 = nn.Conv2d(64, 64, 4, stride=2, padding=1)       # ->64, 64 (preserve)
        self.e3a = ResBlock(64, 128)                              # double 64->128
        self.e3b = ResBlock(128, 128)                             # skip s3 @64, 128
        self.d3 = nn.Conv2d(128, 128, 4, stride=2, padding=1)     # ->32, 128 (preserve)
        self.e4a = ResBlock(128, 256)                             # double 128->256
        self.attn = Attention(256)                                # Attention @ 32, 256
        self.e4b = ResBlock(256, 256)                             # skip s4 @32, 256
        self.d4 = nn.Conv2d(256, 256, 4, stride=2, padding=1)     # ->16, 256 (preserve)
        self.e5a = ResBlock(256, 512)                             # double 256->512
        self.e5b = ResBlock(512, 512)
        self.e5c = ResBlock(512, 512)
        self.esia1 = ESIA(512)                                    # ESIA#1 @ 1/16 -> Yc1
        self.cmid = nn.Conv2d(512, 256, 3, padding=1)             # 512 -> 256 (Conv2D 512,256)

        # ---- Decoder (bilinear up + skip concat) ----
        # up to 32 and concat the 32-res 256ch skip (e4b output)
        self.r1 = ResBlock(256 + 256, 256)                        # concat up(256)+s4(256)=512
                                                                  # (Fig.4 draws 768, but that
                                                                  # contradicts its own Conv2D
                                                                  # 512,256 above; 512 is the
                                                                  # self-consistent value)
        self.r1b = ResBlock(256, 256)
        self.esia2 = ESIA(256)                                    # ESIA#2 @ 1/8 -> Yc2
        self.c2 = nn.Conv2d(256, 128, 3, padding=1)
        # up to 64 and concat the 64-res 128ch skip (e3b)
        self.r2 = ResBlock(128 + 128, 128)
        self.r2b = ResBlock(128, 128)
        self.c3 = nn.Conv2d(128, 64, 3, padding=1)
        # up to 128 and concat the 128-res 64ch skip (e2b)
        self.r3 = ResBlock(64 + 64, 64)
        self.r3b = ResBlock(64, 64)
        self.c4 = nn.Conv2d(64, 32, 3, padding=1)
        # up to 256 and concat the 256-res 32ch skip (e1b)
        self.r4 = ResBlock(32 + 32, 32)
        self.r4b = ResBlock(32, 32)
        self.head = nn.Conv2d(32, 1, 1)

        # linear projection of the coarse DEMs to a single channel (already 1ch
        # from ESIA, kept explicit for clarity / future use)
        self.base = base
        # The encoder/decoder widths above are transcribed verbatim from Fig. 4
        # and are FIXED (32/64/128/256/512); `base` does not rescale them. The
        # final feature map handed to the threshold head is always 32 channels.
        self.feat_ch = 32

    def forward(self, depth: torch.Tensor):
        # `depth` is the generator input: channel 0 is the depth (elevation)
        # projection; channels 1.. (when present) are radiometry rasters
        # (intensity, multi-return fraction). The stem consumes all channels, but
        # ESIA's coarse-DEM interpolation (Eq.4, Y_coarse = AttnScore.X_resized)
        # is an ELEVATION, so it must use the depth channel only.
        depth_ch = depth[:, :1]                    # (B,1,H,W) elevation only
        # ---- Encoder (downsample preserves channels; first ResBlock doubles) ----
        x = self.stem(depth)                       # 256, 32   (all input channels)
        s1 = self.e1b(self.e1a(x))                 # skip @256-res, 32ch
        x = self.d1(s1)                            # 128, 32  (preserve)
        s2 = self.e2b(self.e2a(x))                 # e2a 32->64; skip @128-res, 64ch
        x = self.d2(s2)                            # 64, 64   (preserve)
        s3 = self.e3b(self.e3a(x))                 # e3a 64->128; skip @64-res, 128ch
        x = self.d3(s3)                            # 32, 128  (preserve)
        x = self.e4a(x)                            # 32, 256  (128->256 double)
        x = self.attn(x)                           # Attention @ 32, 256
        s4 = self.e4b(x)                           # skip @32-res, 256ch
        x = self.d4(s4)                            # 16, 256  (preserve)
        x = self.e5c(self.e5b(self.e5a(x)))        # e5a 256->512; 16, 512
        x, yc1 = self.esia1(x, depth_ch)           # ESIA#1 -> Yc1 @1/16
        x = self.cmid(x)                           # 16, 256

        # ---- Decoder ----
        x = up2x(x)                                # 32, 256
        x = self.r1(torch.cat([x, s4], 1))         # concat 256+256
        x = self.r1b(x)
        x, yc2 = self.esia2(x, depth_ch)           # ESIA#2 -> Yc2 @1/8
        x = self.c2(x)                             # 32, 128
        x = up2x(x)                                # 64, 128
        x = self.r2(torch.cat([x, s3], 1))         # concat 128+128
        x = self.r2b(x)
        x = self.c3(x)                             # 64, 64
        x = up2x(x)                                # 128, 64
        x = self.r3(torch.cat([x, s2], 1))         # concat 64+64
        x = self.r3b(x)
        x = self.c4(x)                             # 128, 32
        x = up2x(x)                                # 256, 32
        x = self.r4(torch.cat([x, s1], 1))         # concat 32+32
        feat = self.r4b(x)                         # 256, 32  (for theta head)
        y = torch.tanh(self.head(feat))            # 256, 1
        return {"Y": y, "Yc1": yc1, "Yc2": yc2, "feat": feat}

    def last_layer(self):
        return self.head.weight
