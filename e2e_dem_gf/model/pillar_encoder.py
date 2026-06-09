"""Learned point->pseudo-image projection (CHANGES #48).

This is the PillarNeXt grid encoder (Li et al., CVPR 2023, Sec. 3.1):
"MLPs followed by max pooling" turning raw points into a pseudo image.
It replaces ONLY stage (1) of the paper -- the fixed Gaussian-splat
projection (Eq. 1) -- with a LEARNED projection; the conv generator,
ESIA, decoder, multiscale Charbonnier, adaptive-lambda patch GAN and the
scalar-theta GF rule are untouched. Per-point inputs are raw (out-grid
xy, z in the raster normalisation 2z/ztop-1, intensity robust-z, n_norm);
the 8-dim per-point augmentation [dx,dy to cell centre; x,y,z offsets to
the pillar mean] is the published recipe, not a hand-designed statistic.
An empty pillar is genuinely empty (zeros) -- no fabricated envelope.
"""
import torch
import torch.nn as nn


class PillarEncoder(nn.Module):
    def __init__(self, out_ch: int = 32, hidden: int = 64):
        super().__init__()
        self.out_ch = int(out_ch)
        self.net = nn.Sequential(nn.Linear(8, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, self.out_ch))

    def forward(self, xy, attr, bidx, B, hw):
        # Dynamic voxelization (MVF, Zhou et al. 2020): xy (P,2) float
        # out-grid coords for ALL returns in the batch, flat; attr (P,3) =
        # [z_n, intensity, n_norm]; bidx (P,) long sample index; B batch
        # size; hw = (H, W). No cap, no padding, no mask -- and therefore
        # deterministic by construction.
        H, W = int(hw[0]), int(hw[1])
        dev = xy.device
        if xy.shape[0] == 0:
            return torch.zeros(B, self.out_ch, H, W, device=dev)
        xs = xy[:, 0].clamp(0.0, W - 1.001)
        ys = xy[:, 1].clamp(0.0, H - 1.001)
        ix = xs.floor(); iy = ys.floor()
        flat = bidx * (H * W) + (iy * W + ix).long()             # (P,)
        ones = torch.ones_like(xs)
        cnt = torch.zeros(B * H * W, device=dev, dtype=xs.dtype)
        cnt = cnt.scatter_add(0, flat, ones).clamp(min=1.0)

        def smean(v):
            s = torch.zeros(B * H * W, device=dev, dtype=v.dtype)
            s = s.scatter_add(0, flat, v)
            return (s / cnt).gather(0, flat)

        z = attr[:, 0]
        f = torch.stack([xs - (ix + 0.5), ys - (iy + 0.5),
                         z, attr[:, 1], attr[:, 2],
                         xs - smean(xs), ys - smean(ys),
                         z - smean(z)], -1)
        h = self.net(f)                                          # (P,C)
        out = torch.full((B * H * W, self.out_ch), float("-inf"),
                         device=dev, dtype=h.dtype)
        out = out.scatter_reduce(0, flat[:, None].expand(-1, self.out_ch),
                                 h, reduce="amax", include_self=True)
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        return (out.view(B, H * W, self.out_ch).permute(0, 2, 1)
                .reshape(B, self.out_ch, H, W))
