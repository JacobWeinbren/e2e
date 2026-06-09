"""Per-point MeanFlow head on vertical displacement (CHANGES #52).

Implements the MeanFlow objective exactly as in the user-supplied paper
(OT-MeanFlow3D, arXiv 2509.22592v3): average-velocity field u(x_t, r, t)
(eq. 10), straight path X_t = (1-t)X0 + tX1 with v = X1 - X0 (Alg. 1,
line 8), t,r ~ U(0,1) with r <= t (Alg. 1, line 6), training target
v_tgt = u_pred + (t-r) * sg(v * du/dx + du/dt) regressed onto v with
plain MSE (eqs. 12-13), and one-step sampling x0_hat = x1 - u(x1, 0, 1)
(eq. 14; multi-step per Alg. 2 with the (t-s) interval factor since u is
an AVERAGE velocity). The paper's mini-batch OT coupling solves set
correspondence between UNPAIRED clouds; here every return is paired with
the terrain directly beneath it (EA TIN), i.e. the coupling is identity
in (x, y) and transport is 1-D vertical -- so OT degenerates and only
the MeanFlow core is needed. Displacement is learned in the codebase's
own normalisation: dz_n = 2 * dz / ztop (the difference form of the
raster 2z/ztop - 1), no new constants.
"""
import math
import torch

# Displacement scale (CHANGES #54). dz = z - terrain is OBJECT HEIGHT
# (vegetation/buildings, ~0-40 m everywhere); normalising by ztop
# conflated it with terrain RELIEF, so the prior injected +-ztop/2 m
# of noise (+-129 m on a 258 m Mountain tile) around +-20 m signals,
# crushing SNR exactly where relief is large (ep-1 evidence: Mountain
# ckpt 62 m vs Village 13 m). Fixed metre scale; ztop args retained
# for signature compatibility but unused.
DZ_SCALE_M = 10.0
import torch.nn as nn
import torch.nn.functional as F


def _temb(s, dim=8):
    # LOW-frequency sinusoidal embedding of a scalar in [0,1]. The MeanFlow
    # bootstrap target contains d/dt u via the JVP, so the embedding's
    # derivative scale enters the objective directly: NLP-style x1000
    # frequencies make |d/dt u| ~ O(1e3) and detonate training (divergence
    # reproduced by the learning test). Frequencies pi..8*pi keep the
    # target Lipschitz scale ~O(25).
    half = dim // 2
    freqs = (2.0 ** torch.arange(half, device=s.device, dtype=s.dtype)
             ) * math.pi
    a = s[:, None] * freqs[None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class MeanFlowHead(nn.Module):
    def __init__(self, cond_ch: int = 32, attr_ch: int = 3,
                 hidden: int = 128):
        super().__init__()
        self.cond_ch = int(cond_ch)
        d_in = 1 + self.cond_ch + attr_ch + 16   # x_t, cond, attrs, t/r emb
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    # ---- conditioning: bilinear feature gather at point xy (out-grid) ----
    @staticmethod
    def gather(feat, xy, bidx):
        # feat (B,C,H,W); xy (P,2) pixel coords; bidx (P,) long -> (P,C)
        B, C, H, W = feat.shape
        out = feat.new_zeros(xy.shape[0], C)
        gx = (xy[:, 0] + 0.5) / W * 2.0 - 1.0
        gy = (xy[:, 1] + 0.5) / H * 2.0 - 1.0
        g = torch.stack([gx, gy], -1)
        for b in range(B):
            m = bidx == b
            if not bool(m.any()):
                continue
            sm = F.grid_sample(feat[b:b + 1], g[m].view(1, 1, -1, 2),
                               mode="bilinear", align_corners=False,
                               padding_mode="border")
            out[m] = sm[0, :, 0].transpose(0, 1)
        return out

    def u(self, x_t, r, t, cond):
        # x_t,r,t (P,); cond (P,cond_ch+attr_ch) -> average velocity (P,)
        f = torch.cat([x_t[:, None], cond,
                       _temb(t), _temb(r)], -1)
        return self.net(f)[:, 0]

    def loss(self, feat, xy, attr, bidx, dz_m, dz_mask, ztop):
        """MeanFlow loss on paired vertical displacement.
        feat (B,C,H,W) conditioning field (grads flow to the conditioner);
        xy (P,2), attr (P,3), bidx (P,); dz_m (P,) metres; dz_mask (P,);
        ztop (B,)."""
        m = dz_mask > 0.5
        if not bool(m.any()):
            return feat.new_zeros(())
        xy, attr, bidx = xy[m], attr[m], bidx[m]
        x0 = dz_m[m] / DZ_SCALE_M                        # data (normalised)
        x1 = torch.randn_like(x0)                        # prior N(0, I)
        P = x0.shape[0]
        a = torch.rand(P, device=x0.device, dtype=x0.dtype)
        b = torch.rand(P, device=x0.device, dtype=x0.dtype)
        t = torch.maximum(a, b)
        r = torch.minimum(a, b)                          # r <= t (Alg. 1)
        # MeanFlow stabilisers (Geng et al. [12], which the uploaded paper
        # builds on; documented deviation from Alg. 1's letter): uniform
        # r <= t makes the pure-FM anchor r = t measure-zero, and with
        # plain MSE the self-referential bootstrap target diverges -- the
        # learning test in tests/ reproduces this. So: r = t on most
        # samples (anchor), bootstrapped r < t on a 25% fraction.
        boot = torch.rand(P, device=x0.device, dtype=x0.dtype) < 0.25
        r = torch.where(boot, r, t)
        x_t = (1.0 - t) * x0 + t * x1
        v = x1 - x0
        cond = torch.cat([self.gather(feat, xy, bidx), attr], -1)
        u_pred = self.u(x_t, r, t, cond)
        with torch.no_grad():
            cnd = cond.detach()
            rr = r.detach()
            fn = lambda x_, t_: self.u(x_, rr, t_, cnd)  # noqa: E731
            _, dudt = torch.func.jvp(
                fn, (x_t.detach(), t.detach()),
                (v.detach(), torch.ones_like(t)))
        v_tgt = u_pred + (t - r) * dudt                  # eq. (13); sg via
        err = v_tgt - v                                  # the no_grad JVP
        # MeanFlow adaptive weighting: w = 1/(sg(err^2)+c)^p tempers the
        # exploding-target tail (L1-like for large errors), p=0.5, c=1e-3.
        w = (err.detach() ** 2 + 1e-3).pow(-0.5)
        return (w * err ** 2).mean()

    @torch.no_grad()
    def sample_dz(self, feat, xy, attr, bidx, ztop, steps=1, seed=0):
        """Sample displacement (METRES) for points; eq. 14 / Alg. 2."""
        cond = torch.cat([self.gather(feat, xy, bidx), attr], -1)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        x = torch.randn(xy.shape[0], generator=g).to(xy.device,
                                                     xy.dtype)
        ts = torch.linspace(1.0, 0.0, int(steps) + 1,
                            device=xy.device, dtype=xy.dtype)
        for i in range(int(steps)):
            t1, t0 = ts[i], ts[i + 1]
            tt = torch.full_like(x, float(t1))
            rr = torch.full_like(x, float(t0))
            x = x - (t1 - t0) * self.u(x, rr, tt, cond)
        return x * DZ_SCALE_M                            # back to metres
