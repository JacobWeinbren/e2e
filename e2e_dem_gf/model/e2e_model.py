"""End-to-end model: DEM generator (+ optional learnable per-pixel threshold field).

Deviations from Xu et al. (TGRS 2026) that this class encodes:
  * the generator ingests EXTRA INPUT CHANNELS (intensity + return-count rasters)
    alongside the depth projection, so the bare-earth surface can depend on
    radiometry -- this is what lets it tell solid rock (single return) from
    vegetation (penetrable) when deciding the DTM. `in_ch` = 1 (depth only) or 3
    (depth + intensity + returns). Everything downstream (the GF decision) stays
    the paper's simple residual rule; radiometry enters ONLY here, where the
    generator's local+global context already lives.
  * an optional learnable per-pixel threshold field theta(x,y) (the paper's own
    stated future work; the paper itself uses a single hand-tuned scalar). The
    GF decision is the paper's hard rule |z - DEM| < theta -- there is NO soft
    classification temperature anywhere (theta is trained with a margin hinge;
    see threshold_head.gf_hinge_loss).
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .generator import Generator
from .discriminator import Discriminator
from .threshold_head import ThresholdHead, PointThresholdHead
from .init_weights import apply_pix2pix_init


class E2EDEMGF(nn.Module):
    def __init__(self, base: int = 32, learn_threshold: bool = True,
                 theta_min: float = 0.1, theta_max: float = 0.9,
                 in_ch: int = 1, theta_extra_radiometry: bool = False,
                 point_theta: bool = False,
                 point_context: bool = False,
                 point_context_radius_m: float = 10.0,
                 point_context_k: int = 32,
                 encoder: str = "projection",
                 pillar_dim: int = 32,
                 p2p_meanflow: bool = False,
                 mf_hidden: int = 128,
                 gf_classifier: bool = False,
                 gf_temporal: bool = False):
        super().__init__()
        self.in_ch = in_ch
        # Route the RAW radiometry channels (intensity, returns) directly
        # into the threshold head. The trunk features are curated by the
        # DEM objective and may discard surface-type distinctions that do
        # not change the surface (bright rocky single-return vs smooth
        # grass on identical terrain) -- exactly the distinctions theta
        # needs (rocks => wide band, mown grass => tight band). Bypassing
        # the curation lets the hinge condition theta on them directly.
        self._theta_extra = bool(theta_extra_radiometry) and in_ch >= 3
        # per-POINT threshold modulation (see PointThresholdHead): each
        # return gets theta_i from the field + its own attributes. Requires
        # radiometry inputs and the learnable field.
        self.point_theta = (bool(point_theta) and learn_threshold
                            and in_ch >= 3)
        # CHANGES #48: optional LEARNED projection (PillarNeXt grid
        # encoder) replacing the fixed Gaussian splat. The generator and
        # everything downstream are identical in both modes.
        self.encoder = str(encoder)
        if self.encoder == "pillar":
            from .pillar_encoder import PillarEncoder
            in_ch = int(pillar_dim)
            self.pillar = PillarEncoder(out_ch=in_ch)
        else:
            self.pillar = None
        self.gen = Generator(base=base, in_ch=in_ch)
        self.disc = Discriminator()
        self.learn_threshold = learn_threshold
        if learn_threshold:
            # feat width comes from the generator (fixed 32 by Fig.4), NOT from
            # `base` -- the generator's widths are hard-coded, so `base` is a
            # no-op for it and must not be used to size the threshold head.
            self.thresh = ThresholdHead(c_in=self.gen.feat_ch, theta_min=theta_min,
                                        theta_max=theta_max,
                                        extra_ch=2 if self._theta_extra else 0)
        # pix2pix / DCGAN init (reference [49]): conv/linear ~ N(0,0.02),
        # norm ~ N(1,0.02), biases 0. Essential for stable GAN training; the
        # PyTorch default (Kaiming) conv init is larger and overshoots.
        # CHANGES #52: per-point MeanFlow displacement head (P2P).
        if bool(p2p_meanflow):
            from .mf_head import MeanFlowHead
            self.mf = MeanFlowHead(cond_ch=self.gen.feat_ch,
                                   hidden=int(mf_hidden))
        else:
            self.mf = None
        # CHANGES #55: learned ground/non-ground decision replacing the
        # residual-threshold rule entirely. Inputs: signed residual to the
        # predicted DEM (the paper's signal, now a FEATURE), point attrs,
        # and the ESIA feature field at the point (= nearby predicted
        # ground context). Trained with BCE on labels; conditioner frozen
        # per-step (pure readout: zero risk to DEM quality).
        # CHANGES #57: +3 temporal-prior features (DC3DCD pattern --
        # change-related features as INPUT): residual to the previous
        # epoch's DTM, prev-vs-predicted terrain change gate, and the
        # prior-availability mask (sentinel when no earlier survey).
        self.gf_temporal = bool(gf_temporal)
        _din = self.gen.feat_ch + 4 + (3 if self.gf_temporal else 0)
        if bool(gf_classifier):
            self.gfc = nn.Sequential(
                nn.LayerNorm(_din),
                nn.Linear(_din, 128), nn.SiLU(),
                nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
        else:
            self.gfc = None
        self.point_context = bool(point_context) and bool(point_theta)
        self.point_context_radius_m = float(point_context_radius_m)
        self.point_context_k = int(point_context_k)
        if self.point_theta:
            self.point_head = PointThresholdHead(
                theta_min=theta_min, context=self.point_context)
        apply_pix2pix_init(self.gen, self.disc)
        if learn_threshold:
            apply_pix2pix_init(self.thresh)
        # NOTE: the point head is NOT pix2pix-initialised -- it zero-inits
        # its own last layer for exact theta-field passthrough at init
        # (see PointThresholdHead).

    def theta_extra(self, x):
        """Radiometry channels for the threshold head (None when the route
        is disabled or the input has no radiometry)."""
        return x[:, 1:3] if (self._theta_extra and x.shape[1] >= 3) else None

    def gf_logits(self, feat, xy, resid_m, z_n, inten, nret,
                  extra=None):
        """(B,C,H,W), (B,N,2), (B,N)x4 [, extra (B,N,3)] -> logits."""
        from .mf_head import MeanFlowHead
        B, N = resid_m.shape
        bidx = torch.arange(B, device=xy.device).repeat_interleave(N)
        f = MeanFlowHead.gather(feat, xy.reshape(-1, 2), bidx)
        s = torch.stack([resid_m.reshape(-1) / 10.0, z_n.reshape(-1),
                         inten.reshape(-1), nret.reshape(-1)], -1)
        if self.gf_temporal:
            if extra is None:
                extra = torch.zeros(B, N, 3, device=s.device,
                                    dtype=s.dtype)
            s = torch.cat([s, extra.reshape(-1, 3)], -1)
        return self.gfc(torch.cat([f, s], -1))[:, 0].view(B, N)

    def forward(self, x, pp=None):
        """x: (B, in_ch, H, W) rasters. PILLAR mode: pp = (pp_xy, pp_attr,
        pp_bidx) flat points become the GENERATOR input via the learned
        projection; x keeps carrying the depth/radiometry rasters, which
        remain valid ancillary data for the theta-extra route even though
        the generator no longer consumes them."""
        xg = x
        if self.pillar is not None and pp is not None:
            xg = self.pillar(pp[0], pp[1], pp[2], x.shape[0], x.shape[-2:])
        out = self.gen(xg)
        if self.learn_threshold:
            out["theta"] = self.thresh(out["feat"],
                                       extra=self.theta_extra(x))
        return out

    @staticmethod
    def classify(dem_m, pz, xy_pix, theta):
        """Hard GF on a (merged) grid -- the paper's rule. dem_m (1,1,H,W)
        metres; theta a scalar (paper baseline) or (1,1,H,W) raster (this
        extension). Ground iff |z - DEM| < theta. Returns bool mask (N,)."""
        from .threshold_head import sample_raster
        dem_p = sample_raster(dem_m, xy_pix)[0]
        resid = (pz - dem_p).abs()
        if torch.is_tensor(theta) and theta.dim() == 4:
            th = sample_raster(theta, xy_pix)[0]
        else:
            th = float(theta)
        return resid < th


def build_e2e_model(cfg, dev):
    """Single source of truth for constructing E2EDEMGF from a config dict.
    Used by the inference scripts (evaluate.py, scripts/17/18 LAZ exporters)
    so they match train.py EXACTLY -- in particular in_ch (3 with generator
    radiometry, else 1), which also gates the threshold head's radiometry
    extras (extra_ch=2) and the per-point head. Mirrors train.py."""
    m = cfg["model"]
    in_ch = 3 if m.get("generator_radiometry", True) else 1
    return E2EDEMGF(
        point_theta=m.get("point_theta", False),
        point_context=m.get("point_context", False),
        point_context_radius_m=m.get("point_context_radius_m", 10.0),
        point_context_k=m.get("point_context_k", 32),
        encoder=m.get("encoder", "projection"),
        pillar_dim=m.get("pillar_dim", 32),
        p2p_meanflow=m.get("p2p_meanflow", False),
        mf_hidden=m.get("mf_hidden", 128),
        gf_classifier=m.get("gf_classifier", False),
        gf_temporal=m.get("gf_temporal", False),
        theta_extra_radiometry=m.get("theta_extra_radiometry", False),
        base=m["base"],
        learn_threshold=m.get("learn_threshold", True),
        theta_min=m["theta_min"],
        theta_max=m["theta_max"],
        in_ch=in_ch).to(dev)
