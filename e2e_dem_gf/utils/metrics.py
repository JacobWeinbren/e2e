"""GF metrics, matching the OpenGF / Xu conventions.

Labels (internal): 1 = non-ground (NG), 0 = ground (GR), to mirror the
TP1/TP2 bookkeeping of OpenGF Eqs. (1)-(3):
    TP1/FP1 = NG correct/incorrect ; TP2/FP2 = GR correct/incorrect.
RMSE is between predicted and reference DEM rasters (metres).
"""
from __future__ import annotations
import numpy as np


def classification_metrics(pred_ng: np.ndarray, gt_ng: np.ndarray) -> dict:
    pred_ng = pred_ng.astype(bool); gt_ng = gt_ng.astype(bool)
    TP1 = int(( pred_ng &  gt_ng).sum())   # NG correct
    FP1 = int(( pred_ng & ~gt_ng).sum())   # GR called NG
    TP2 = int((~pred_ng & ~gt_ng).sum())   # GR correct
    FP2 = int((~pred_ng &  gt_ng).sum())   # NG called GR
    tot = max(TP1 + TP2 + FP1 + FP2, 1)
    iou1 = TP1 / max(TP1 + FP1 + FP2, 1)
    iou2 = TP2 / max(TP2 + FP2 + FP1, 1)
    return {"OA": 100.0 * (TP1 + TP2) / tot,
            "IoU1": 100.0 * iou1, "IoU2": 100.0 * iou2,
            "mIoU": 100.0 * 0.5 * (iou1 + iou2),
            "TP1": TP1, "FP1": FP1, "TP2": TP2, "FP2": FP2}


def dem_rmse(pred_dem: np.ndarray, ref_dem: np.ndarray,
             valid: np.ndarray | None = None) -> float:
    d = pred_dem - ref_dem
    if valid is not None:
        d = d[valid]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d * d))) if d.size else float("nan")


def dem_error_stats(pred_dem, ref_dem, valid=None) -> dict:
    d = np.abs(pred_dem - ref_dem)
    if valid is not None:
        d = d[valid]
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"rmse": float("nan")}
    return {"rmse": float(np.sqrt(np.mean(d * d))),
            "mae": float(d.mean()), "median": float(np.median(d)),
            "p95": float(np.percentile(d, 95)),
            "p99": float(np.percentile(d, 99)), "max": float(d.max())}


# --------------------------------------------------------------------------
# Standards-based DEM accuracy suite.
#
# The headline raster RMSE (above) stays UNCHANGED and unmasked -- it is the
# paper-comparable metric (Xu et al. compute RMSE between generated and GT
# DEMs). The additions below follow how the geomatics literature reports
# vertical accuracy when the reference itself is partly interpolated:
#
#  * Hoehle & Hoehle (2009, ISPRS J.): DEM errors are typically NON-normal
#    (vegetation / interpolation tails), so report median, NMAD
#    (= 1.4826 x MAD, a robust sigma), and sample quantiles (Q68/Q95)
#    alongside RMSE.
#  * ASPRS Positional Accuracy Standards: STRATIFY vertical accuracy by land
#    cover instead of censoring -- NVA (non-vegetated, RMSE) vs VVA
#    (vegetated, 95th percentile, because canopy blocks pulses -> sparse
#    ground points -> poorly modelled reference). Ed.2: the compromised
#    stratum is "tested and reported as found", never pass/fail. Our analog
#    of the land-cover axis is DISTANCE TO THE NEAREST LABELLED GROUND
#    SAMPLE, the actual mechanism behind interpolated GT.
#  * ASPRS checkpoints: accuracy is assessed against MEASURED points. Our
#    analog: residuals of the predicted DEM at the labelled ground points
#    themselves -- no interpolated truth anywhere in that comparison.
#  * ISPRS filter-test protocol (Sithole & Vosselman): the classification
#    side reports Type I / Type II / total error (+ kappa) per class; DEM
#    error at NON-ground points is not meaningful (a DTM should not match
#    canopy), so "non-ground accuracy" is a classification question.
# --------------------------------------------------------------------------

SUPPORT_EDGES = (1.0, 4.0, 16.0)
# Ground-support strata edges (metres, distance to nearest labelled ground
# sample). EA tiles are >~2 pts/m^2, so open ground has sub-metre ground
# spacing: <=1 m ~ directly measured GT; 1-4 m small shadows; 4-16 m canopy
# gaps where the TIN stretches; >16 m pure interpolation. A x4 geometric
# ladder. ALL strata are reported; nothing is excluded from the headline.


def robust_error_stats(e) -> dict:
    """Hoehle & Hoehle (2009) robust suite over SIGNED errors e."""
    e = np.asarray(e, np.float64)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {}
    a = np.abs(e)
    med = float(np.median(e))
    return {"rmse": float(np.sqrt(np.mean(e * e))), "mae": float(a.mean()),
            "bias": float(e.mean()), "med": med,
            "nmad": float(1.4826 * np.median(np.abs(e - med))),
            "q68": float(np.percentile(a, 68.3)),
            "q95": float(np.percentile(a, 95.0)), "n": int(e.size)}


def checkpoint_stats(resid, sel=None) -> dict:
    """ASPRS-checkpoint analog: residuals of the DEM at measured ground
    points. RMSE/MAE/median over |resid|; sel optionally masks to ground."""
    r = np.asarray(resid, np.float64)
    if sel is not None:
        r = r[np.asarray(sel, bool)]
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {"rmse": float("nan"), "mae": float("nan"),
                "med": float("nan"), "n": 0}
    a = np.abs(r)
    return {"rmse": float(np.sqrt(np.mean(r * r))), "mae": float(a.mean()),
            "med": float(np.median(a)), "n": int(r.size)}


def ground_support_dist(ground_iy, ground_ix, H, W, sy_m, sx_m):
    """Distance (m) from every grid pixel to the nearest labelled ground
    sample. Per-axis sampling because crops can be anisotropic."""
    occ = np.zeros((H, W), bool)
    if len(ground_ix):
        occ[ground_iy, ground_ix] = True
    if not occ.any():
        return np.full((H, W), 1e6, np.float32)
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~occ, sampling=(sy_m, sx_m)).astype(np.float32)


def support_strata(e, dist, edges=SUPPORT_EDGES) -> list:
    """Error stats stratified by ground-support distance. Returns a list of
    dicts (stratum, rmse, q95, share, n); every stratum reported as found."""
    e = np.asarray(e, np.float64); d = np.asarray(dist, np.float64)
    ok = np.isfinite(e) & np.isfinite(d)
    e, d = e[ok], d[ok]
    out, lo = [], 0.0
    for hi in list(edges) + [float("inf")]:
        sel = (d <= hi) if lo == 0 else ((d > lo) & (d <= hi))
        lab = (f"<={hi:g}m" if lo == 0
               else (f">{lo:g}m" if not np.isfinite(hi) else f"{lo:g}-{hi:g}m"))
        if sel.any():
            ee = e[sel]
            out.append({"stratum": lab,
                        "rmse": float(np.sqrt(np.mean(ee * ee))),
                        "q95": float(np.percentile(np.abs(ee), 95.0)),
                        "share": float(sel.mean()), "n": int(sel.sum())})
        else:
            out.append({"stratum": lab, "rmse": float("nan"),
                        "q95": float("nan"), "share": 0.0, "n": 0})
        lo = hi
    return out
