"""Losses for the DEM-generation GAN (Sec. III-B-3 of Xu et al.).

  * Charbonnier reconstruction at 3 scales (Eq. 6)
  * Hinge adversarial loss (Eq. 7)
  * VQGAN-style adaptive adversarial weight (Eq. 8)
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def charbonnier(x, y, eps: float = 1e-3, mask=None):
    # eps is the standard Charbonnier smoothing constant (1e-3) from the image-
    # restoration literature the paper cites for CL [47]; the paper uses CL but
    # does not state eps, so this is the canonical value, not a tuned one.
    """Charbonnier (smooth-L1-ish) loss over VALID pixels only. Invalid pixels are
    any non-finite target/prediction, plus -- if ``mask`` (broadcastable to y) is
    given -- positions where mask <= 0.5. ``mask`` excludes no-return voids, whose
    GT is only TIN interpolation across a gap (no measured ground), so training
    against it would fit fabricated surface."""
    m = torch.isfinite(y) & torch.isfinite(x)
    if mask is not None:
        m = m & (mask > 0.5)
    if not bool(m.any()):
        return (x * 0.0).sum()                     # keeps graph, zero grad
    d = (x - y)[m]
    return torch.sqrt(d * d + eps * eps).mean()


def multiscale_recon(out: dict, gt_full: torch.Tensor, mask_full=None):
    """gt_full: (B,1,H,W) normalised GT DEM. Resizes to match coarse heads. If
    ``mask_full`` (B,1,H,W in {0,1}) is given, it is resized NEAREST to each scale
    and used to exclude void pixels from the loss at every scale (the GT itself is
    kept finite so the bilinear GT resize is not poisoned by NaNs)."""
    y, yc1, yc2 = out["Y"], out["Yc1"], out["Yc2"]
    g1 = F.interpolate(gt_full, size=yc1.shape[-2:], mode="bilinear",
                       align_corners=False)
    g2 = F.interpolate(gt_full, size=yc2.shape[-2:], mode="bilinear",
                       align_corners=False)
    m0 = m1 = m2 = None
    if mask_full is not None:
        m0 = mask_full
        m1 = F.interpolate(mask_full, size=yc1.shape[-2:], mode="nearest")
        m2 = F.interpolate(mask_full, size=yc2.shape[-2:], mode="nearest")
    return (charbonnier(yc1, g1, mask=m1) + charbonnier(yc2, g2, mask=m2)
            + charbonnier(y, gt_full, mask=m0))


def hinge_d_loss(d_real, d_fake):
    return F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()


def hinge_g_loss(d_fake):
    return -d_fake.mean()


@torch.no_grad()
def _norm(g):
    return 0.0 if g is None else g.detach().norm()


def adaptive_adv_weight(rec_loss, adv_loss, last_layer, clamp_max: float = 3.5):
    """Adaptive adversarial weight -- Eq. 8 of Xu et al. (the paper being
    implemented):
        lambda = ||grad_lastlayer[L_rec]|| / (||grad_lastlayer[L_adv]|| + 1e-6)
    clamped to [0, 3.5]. BOTH constants are the paper's: it prints 10^-6 in the
    denominator and states "lambda is automatically adjusted between [0, 3.5]".
    This adapts the adaptive-weight idea of Esser et al. 2021 [48] (VQGAN) --
    whose own reference code instead uses 1e-4 in the denominator and clamps to
    [0, 1e4] -- so the numbers here are deliberately the paper's, not [48]'s."""
    gr = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    ga = torch.autograd.grad(adv_loss, last_layer, retain_graph=True)[0]
    lam = (gr.norm() / (ga.norm() + 1e-6)).clamp(0.0, clamp_max).detach()
    # clamp() does NOT remove NaN/Inf (a non-finite input passes straight
    # through). A non-finite lambda would make lossG = rec + lambda*adv non-finite
    # and corrupt the generator on the next step, so fall back to 0 (pure
    # reconstruction for this batch) if the ratio is not finite.
    if not torch.isfinite(lam):
        lam = torch.zeros((), device=lam.device, dtype=lam.dtype)
    return lam


def project_out_conflict(g_main, g_aux):
    """Asymmetric gradient surgery (Du et al. 2018, "Adapting Auxiliary
    Losses Using Gradient Similarity"; PCGrad, Yu et al. 2020).

    If the auxiliary (adversarial) gradient OPPOSES the main (reconstruction)
    gradient -- negative inner product over the shared parameters -- remove
    its conflicting component by exact projection onto the normal plane of
    the main gradient. The trigger is the SIGN of the inner product and the
    correction is the EXACT projection: no thresholds, no coefficients, no
    schedules. The realized update d = g_main + g_aux' then satisfies
    <d, g_main> = ||g_main||^2 + max(0, <g_aux, g_main>) >= ||g_main||^2,
    i.e. every step is a first-order descent direction for reconstruction
    regardless of discriminator strength. Entries may be None (parameters a
    loss does not touch); they contribute nothing.

    Returns (g_aux_adjusted, conflicted: bool)."""
    dot, msq = None, None
    for a, b in zip(g_main, g_aux):
        if a is None or b is None:
            continue
        d = (a * b).sum(); m = (a * a).sum()
        dot = d if dot is None else dot + d
        msq = m if msq is None else msq + m
    if (dot is None or msq is None
            or not torch.isfinite(dot) or not torch.isfinite(msq)
            or dot >= 0 or msq <= 0):
        return list(g_aux), False
    coef = dot / msq
    out = []
    for a, b in zip(g_main, g_aux):
        if b is None:
            out.append(None)
        elif a is None:
            out.append(b)
        else:
            out.append(b - coef * a)
    return out, True
