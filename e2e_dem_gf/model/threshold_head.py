"""Learnable per-pixel ground threshold field  theta(x,y).

EXTENSION beyond Xu et al. (their GF uses a single per-dataset scalar
threshold theta, tuned by hand; their future work proposes making it
"learnable per terrain complexity"). A single scalar is wrong for two
reasons raised in review:

  (1) BETWEEN tiles: a per-tile scalar is discontinuous -> seams at tile
      boundaries even though the merged DEM is continuous.
  (2) WITHIN a tile: the right threshold varies with local terrain (loose
      over rough/steep ground where the DEM is less certain, tight over
      flat ground) -- a single value per tile is wrong in the interior too.

Both vanish if theta is a CONTINUOUS, conv-decoded raster the same size as
the DEM, merged across overlaps with the SAME feathering as the DEM, and
classification is done once on the merged grid. The head is supervised
end-to-end through a soft (sigmoid) classification loss against the point
labels you already have -- no ground-truth theta is needed. A TV penalty
keeps it smooth; conditioning on local terrain features makes it depend on
*terrain*, not on the tiling grid.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ThresholdHead(nn.Module):
    """feat (B,Cf,H,W) [+ optional extra channels] -> theta (B,1,H,W) m.
    theta_max numeric: sigmoid-scaled into [theta_min, theta_max].
    theta_max None (or inf): theta = theta_min + softplus(.) -- no upper
    bound. The hinge is self-limiting: it pushes theta DOWN below
    non-ground residuals wherever non-ground points exist; where none
    exist everything is ground and a large theta is correct by
    construction, so the per-pixel level is set by the labels rather
    than by a constant. Conv-decoded => spatially smooth."""
    def __init__(self, c_in: int, theta_min: float = 0.1,
                 theta_max=0.9, hidden: int = 32, extra_ch: int = 0):
        super().__init__()
        self.lo = theta_min
        self.hi = None if theta_max is None else float(theta_max)
        self.extra_ch = int(extra_ch)
        self.net = nn.Sequential(
            nn.Conv2d(c_in + extra_ch, hidden, 3, padding=1),
            nn.GroupNorm(min(8, hidden), hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GroupNorm(min(8, hidden), hidden), nn.SiLU(),
            nn.Conv2d(hidden, 1, 1),
        )

    def forward(self, feat, extra=None):
        x = feat if extra is None else torch.cat([feat, extra], 1)
        y = self.net(x)
        if self.hi is None or self.hi == float("inf"):
            return self.lo + F.softplus(y)                # no cap
        return self.lo + (self.hi - self.lo) * torch.sigmoid(y)


def _to_norm_grid(xy_pix, H, W):
    """fractional pixel coords (...,2) [x in [0,W), y in [0,H)] ->
    grid_sample coords in [-1,1] with (x,y) order, shape (B,N,1,2)."""
    gx = 2.0 * xy_pix[..., 0] / max(W - 1, 1) - 1.0
    gy = 2.0 * xy_pix[..., 1] / max(H - 1, 1) - 1.0
    return torch.stack([gx, gy], -1)[:, :, None, :]


def sample_raster(raster, xy_pix):
    """Bilinearly sample (B,1,H,W) raster at per-batch point pixel coords
    xy_pix (B,N,2) -> (B,N)."""
    B, _, H, W = raster.shape
    grid = _to_norm_grid(xy_pix, H, W)
    s = F.grid_sample(raster, grid, mode="bilinear",
                      align_corners=True, padding_mode="border")
    return s[:, 0, :, 0]                                   # (B,N)


def gf_hinge_loss(dem, theta, xy_pix, pz, gt_ground, margin: float = 0.0,
                  weight=None):
    """Temperature-free supervision for the per-pixel threshold field.

    The paper's GF decision is the HARD rule: ground iff |z - DEM| < theta. To
    train a per-pixel theta(x,y) we optimise that rule's margin directly, with
    no softening temperature: for each point with residual r = |z - DEM|,

        ground (y=1):     penalise  relu(r - theta + margin)   -> push theta up   over ground
        non-ground (y=0): penalise  relu(theta - r + margin)   -> push theta down under non-ground

    so theta is driven to sit ABOVE ground residuals and BELOW non-ground
    residuals at every location; in the gap between them the data gradient is
    zero and the TV term (tv_loss) smoothly interpolates theta. With margin=0
    this introduces NO new hyperparameter (unlike a sigmoid temperature), and it
    optimises exactly the hard threshold the paper uses rather than a softened
    surrogate. ``margin`` (metres) optionally adds a dead-zone.

    dem,theta : (B,1,H,W) denormalised metres ; xy_pix (B,N,2) ; pz (B,N) ;
    gt_ground (B,N) in {0,1}; ``weight`` (B,N) masks padding points.
    """
    dem_p = sample_raster(dem, xy_pix)
    th_p = sample_raster(theta, xy_pix)
    r = (pz - dem_p).abs()
    return gf_hinge_from_resid(r, th_p, gt_ground, margin=margin,
                               weight=weight)


def gf_hinge_from_resid(absres, theta_pt, gt_ground, margin: float = 0.0,
                        weight=None):
    """Per-point hinge core shared by the raster field (gf_hinge_loss) and
    the per-POINT head: push theta above ground residuals, below non-ground
    residuals. absres/theta_pt/gt_ground/weight all (B,N)."""
    y = gt_ground.float()
    loss = (y * F.relu(absres - theta_pt + margin) +
            (1.0 - y) * F.relu(theta_pt - absres + margin))   # (B,N) metres
    if weight is not None:
        denom = weight.sum().clamp_min(1.0)
        return (loss * weight).sum() / denom
    return loss.mean()


def point_theta_inputs(dem_m, theta_map, x_in, xy_pix, pz, pt_inten,
                       pt_nret):
    """Per-point feature vector for PointThresholdHead -> (v (B,N,6),
    absres (B,N)). v = [theta_field@xy, depth/intensity/returns rasters@xy,
    the point's OWN normalised intensity, the point's OWN
    (n_returns-1)/(cap-1)].

    The residual is DELIBERATELY excluded from v (it is returned only for
    the loss/rule): if theta_i can see the very quantity it thresholds,
    the hinge is minimised by placing theta just above/below each point's
    OWN residual -- a self-referential classifier, not a threshold. It
    fits the train points without learning surface structure and
    collapses on validation (observed ep-1: theta p50 0.25 m with a
    20 m tail, OA -9). Same rule as the field: residual in the LOSS,
    never in the FEATURES. Caller detaches dem/theta/x as needed."""
    dem_p = sample_raster(dem_m, xy_pix)
    th_p = sample_raster(theta_map, xy_pix)
    ch = [sample_raster(x_in[:, c:c + 1], xy_pix) for c in range(3)]
    v = torch.stack([th_p, ch[0], ch[1], ch[2], pt_inten, pt_nret],
                    dim=-1)
    return v, (pz - dem_p).abs()


class PointThresholdHead(nn.Module):
    """Per-point threshold theta_i as a residual on the field prior:

        theta_i = lo + softplus( g(v) + h(context) + softplus^-1(field - lo) )

    v (IN_DIM=6): [theta_field@xy, depth@xy, inten@xy, returns@xy,
    own intensity (per-tile robust-z), own n_norm]. BOTH g's and h's last
    layers are zero-initialised, so at init theta_i == theta_field exactly
    and every learned deviation is measured against that prior by the
    validation counterfactual / ablation prints.

    Column-attention context (CHANGES #47, optional): each return cross-
    attends to <=K neighbours inside a lateral-radius-r cylinder (unbounded
    z). Tokens are ROTATION-INVARIANT [d_lateral/r, dz/r, intensity, n_norm]
    -- geometry + radiometry only, never labels or DEM residuals (leak
    discipline), and invariant to the train-time flips/rotations by
    construction. An all-masked (empty) cylinder yields c = 0 and the count
    scalar carries the absence signal: nothing beneath a return is itself
    evidence of suspension. forward(v) with nbr=None, or use_context=False,
    skips the branch entirely -- that is the in-run \'without column-
    attention\' counterfactual."""
    IN_DIM = 6
    TOK_DIM = 4

    def __init__(self, hidden=(32, 16), theta_min=0.1, context=False, d=32):
        super().__init__()
        self.lo = float(theta_min)
        dims = [self.IN_DIM] + list(hidden) + [1]
        layers = []
        for a, b in zip(dims[:-1], dims[1:-1]):
            layers += [nn.Linear(a, b), nn.SiLU()]
        layers += [nn.Linear(dims[-2], dims[-1])]
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.context = bool(context)
        if self.context:
            self.tok = nn.Sequential(nn.Linear(self.TOK_DIM, d), nn.SiLU())
            self.qry = nn.Linear(self.IN_DIM, d)
            self.scale = float(d) ** -0.5
            self.h = nn.Sequential(nn.Linear(d + 1, 16), nn.SiLU(),
                                   nn.Linear(16, 1))
            nn.init.zeros_(self.h[-1].weight)
            nn.init.zeros_(self.h[-1].bias)

    @staticmethod
    def _sp_inv(y):
        # inverse softplus, numerically safe for y > 0
        return y + torch.log(-torch.expm1(-y))

    def _ctx(self, v, nbr, mask):
        # v (...,6)   nbr (...,K,4)   mask (...,K) with 1 = valid token
        q = self.qry(v).unsqueeze(-2)                      # (...,1,d)
        k = self.tok(nbr)                                  # (...,K,d)
        att = (q * k).sum(-1) * self.scale                 # (...,K)
        att = att.masked_fill(mask <= 0, float("-inf"))
        w = torch.softmax(att, dim=-1)
        w = torch.nan_to_num(w, nan=0.0)                   # all-masked -> 0
        c = (w.unsqueeze(-1) * k).sum(-2)                  # (...,d)
        n = mask.sum(-1, keepdim=True)
        cnt = torch.log1p(n) / math.log1p(float(nbr.shape[-2]))
        return self.h(torch.cat([c, cnt], dim=-1)).squeeze(-1)

    def forward(self, v, nbr=None, nbr_mask=None, use_context=True):
        z0 = self._sp_inv((v[..., 0] - self.lo).clamp(min=1e-4))
        g = self.net(v).squeeze(-1)
        if self.context and use_context and nbr is not None:
            g = g + self._ctx(v, nbr, nbr_mask)
        return self.lo + F.softplus(g + z0)


def tv_loss(theta):
    """Anisotropic total variation -> smooth theta field."""
    dh = (theta[..., 1:, :] - theta[..., :-1, :]).abs().mean()
    dw = (theta[..., :, 1:] - theta[..., :, :-1]).abs().mean()
    return dh + dw
