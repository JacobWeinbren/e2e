"""Clean DTM-error visualisations.

Why DTM height-error instead of point-error scatter: a misclassified point
only matters insofar as it distorts the terrain surface; the quantity that
feeds downstream use (hydrology, slope, volumes) is the per-pixel elevation
error on the grid. We render it over hillshade for terrain legibility.

Panel design follows the visual language of the literature this repo
implements/compares against:
  * Xu et al. (TGRS'26) Fig. 8: grayscale hillshade DEMs ("HS DEM"), DEM
    overlaid by an error heatmap (brighter = larger error), and point
    PROFILES along a marked line (ground points yellow, non-ground green).
  * GrounDiff (arXiv:2511.10391) Fig. 6: per-row metre colourbars and a
    SIGNED diverging error map with symmetric limits.
  * Chambers, "Semantic Segmentation of Aerial Lidar within GRiD": metrics
    printed inside the figure, errors in red over neutral grey.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import (LightSource, LinearSegmentedColormap, PowerNorm,
                               Normalize, TwoSlopeNorm)
from e2e_dem_gf.utils.metrics import SUPPORT_EDGES, robust_error_stats

# Xu Fig. 8 point-profile colours
_GROUND_C = "#e8b80c"      # ground points: yellow
_NONGND_C = "#2e8b57"      # non-ground points: green
_VOID_HEX = "#e9e7e2"      # flat neutral "no data"
_VOID_RGBA = (0.914, 0.906, 0.886, 1.0)


def hillshade(dem, pixel_size=0.5, vert_exag=None):
    """Soft multi-directional hillshade in [0,1], NaN-safe. vert_exag=None
    picks an ADAPTIVE exaggeration from the tile's relief so flat fenland
    still reads as terrain while mountains aren't over-cooked."""
    z = np.asarray(dem, np.float64)
    fin = z[np.isfinite(z)]
    z = np.nan_to_num(z, nan=float(fin.min()) if fin.size else 0.0)
    if vert_exag is None:
        relief = float(np.percentile(fin, 99) - np.percentile(fin, 1)) if fin.size else 1.0
        vert_exag = float(np.clip(12.0 / max(relief, 0.8), 1.5, 20.0))
    acc = np.zeros_like(z); wsum = 0.0
    for az, w in ((315, 0.55), (45, 0.28), (135, 0.17)):
        ls = LightSource(azdeg=az, altdeg=45)
        acc += w * ls.hillshade(z, vert_exag=vert_exag, dx=pixel_size, dy=pixel_size)
        wsum += w
    hs = acc / wsum
    lo, hi = np.percentile(hs, 2), np.percentile(hs, 98)
    return np.clip((hs - lo) / max(hi - lo, 1e-6), 0, 1) * 0.85 + 0.15


def _elevation_cmap():
    """Soft hypsometric tint (slate -> sea-green -> olive -> khaki -> cream)."""
    anchors = ["#3d6e8e", "#5a9a7c", "#9cbf7a", "#cdbb86", "#e7d9bc", "#f7f3ea"]
    return LinearSegmentedColormap.from_list("hypso", anchors, N=256)


def _error_cmap(alpha_floor=0.05):
    """Heat ramp, TRANSPARENT below alpha_floor of the scale so low error
    reveals the hillshade (fixes the 'everything orange' washout on tiles
    whose p99 error is small)."""
    stops = [(0.00, (1.00, 0.98, 0.78)), (0.22, (1.00, 0.84, 0.32)),
             (0.48, (0.97, 0.55, 0.15)), (0.74, (0.85, 0.21, 0.18)),
             (1.00, (0.55, 0.00, 0.20))]
    xs = np.linspace(0, 1, 256)
    cols = np.zeros((256, 4))
    cols[:, :3] = LinearSegmentedColormap.from_list(
        "_heat", [(p, c) for p, c in stops], N=256)(xs)[:, :3]
    cols[:, 3] = np.clip((np.clip(xs - alpha_floor, 0, None)
                          / max(1 - alpha_floor, 1e-6)) ** 0.9 * 1.15, 0, 1)
    return LinearSegmentedColormap.from_list("err_alpha", cols)


def _signed_cmap():
    cm = plt.get_cmap("RdBu_r").copy()
    cm.set_bad(_VOID_HEX)
    return cm


def _void_layer(valid, shape):
    if valid is None:
        return None
    v = np.asarray(valid, bool)
    if v.all():
        return None
    rgba = np.zeros(shape + (4,), np.float32)
    rgba[~v] = _VOID_RGBA
    return rgba


def _style():
    plt.rcParams.update({
        "font.size": 11, "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.9,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.titlesize": 12.5, "axes.titlepad": 7,
        "figure.titlesize": 15, "figure.titleweight": "semibold",
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "hatch.color": "#5a5a5a", "hatch.linewidth": 0.5})


def _scalebar(ax, pixel_size, length_m=50):
    """Small scale bar bottom-left (length in metres -> pixels)."""
    W = ax.images[0].get_array().shape[1] if ax.images else None
    px = length_m / max(pixel_size, 1e-9)
    if W is None or px > 0.6 * W:
        return
    x0, y0 = 0.04, 0.045
    ax.plot([x0, x0 + px / W], [y0, y0], transform=ax.transAxes,
            color="black", lw=3, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0 + px / W], [y0, y0], transform=ax.transAxes,
            color="white", lw=1.2, solid_capstyle="butt", zorder=11)
    ax.text(x0 + px / (2 * W), y0 + 0.02, f"{length_m:g} m",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9,
            color="black", zorder=11,
            path_effects=None,
            bbox=dict(boxstyle="round,pad=0.15", fc="#ffffffb0", ec="none"))


def _terrain_panel(ax, dem, enorm, pixel_size, valid=None, cmap=None, ve=None):
    cmap = cmap or _elevation_cmap()
    ax.imshow(hillshade(dem, pixel_size, vert_exag=ve), cmap="gray",
              origin="lower", interpolation="bilinear", zorder=0)
    ax.imshow(dem, cmap=cmap, origin="lower", norm=enorm, alpha=0.60,
              interpolation="bilinear", zorder=1)
    vl = _void_layer(valid, dem.shape)
    if vl is not None:
        ax.imshow(vl, origin="lower", interpolation="nearest", zorder=2)
    ax.set_xticks([]); ax.set_yticks([])


def dtm_error_figure(dem_pred, dem_ref, pixel_size=0.5, out_path=None,
                     title="DTM error", err_max=None, gamma=1.0,
                     valid=None, units="m"):
    """Two panels: (1) hillshade + |error| overlay; (2) error CDF with
    RMSE / p95 / p99 marked. Returns dict of stats."""
    err = np.abs(dem_pred - dem_ref).astype(np.float32)
    if valid is not None:
        err = np.where(valid, err, np.nan)
    fin = err[np.isfinite(err)]
    rmse = float(np.sqrt(np.nanmean((dem_pred - dem_ref)[np.isfinite(err)] ** 2)))
    p95 = float(np.nanpercentile(fin, 95)); p99 = float(np.nanpercentile(fin, 99))
    if err_max is None:
        err_max = max(p99, 1e-3)
    hs = hillshade(dem_pred, pixel_size)

    _style()
    fig = plt.figure(figsize=(13.8, 5.5), dpi=200, layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(hs, cmap="gray", origin="lower", interpolation="bilinear")
    norm = PowerNorm(gamma=gamma, vmin=0, vmax=err_max)
    im = ax.imshow(err, cmap=_error_cmap(), origin="lower", norm=norm,
                   interpolation="bilinear")
    vl = _void_layer(valid, err.shape)
    if vl is not None:
        ax.imshow(vl, origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, extend="max")
    cb.set_label(f"|elevation error|  ({units})")
    ax.text(0.015, 0.97, f"RMSE {rmse:.2f} {units}\np95 {p95:.2f}\np99 {p99:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            color="white", bbox=dict(boxstyle="round,pad=0.35",
            fc="#00000099", ec="none"))
    _scalebar(ax, pixel_size)

    ax2 = fig.add_subplot(gs[0, 1])
    s = np.sort(fin)
    cdf = np.linspace(0, 1, s.size)
    ax2.plot(s, cdf, color="#c0392b", lw=2.2)
    ax2.fill_between(s, cdf, color="#e8a598", alpha=0.30)
    for v, lab, col in [(rmse, "RMSE", "#2c7fb8"), (p95, "p95", "#f39c12"),
                        (p99, "p99", "#c0392b")]:
        ax2.axvline(v, color=col, ls="--", lw=1.4)
        ax2.text(v, 0.04, f" {lab}={v:.2f}", color=col, rotation=90,
                 va="bottom", ha="right", fontsize=9)
    ax2.set_xlim(0, err_max * 1.05); ax2.set_ylim(0, 1)
    ax2.set_xlabel(f"|elevation error|  ({units})")
    ax2.set_ylabel("fraction of grid cells <= error")
    ax2.set_title("error distribution (CDF)")
    ax2.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=200); plt.close(fig)
    return {"rmse": rmse, "p95": p95, "p99": p99,
            "mae": float(np.nanmean(fin)), "max": float(np.nanmax(fin))}


def dem_val_panel(depth_in, dem_pred, dem_ref, pixel_size=0.5, out_path=None,
                  title="", valid=None, units="m",
                  pt_xy=None, pt_z=None, pt_ground=None, pt_valid=None,
                  gt_dist=None, ckpt=None, ckpt_resid=None,
                  theta=None, theta_used=None, theta_range=(0.1, 0.9),
                  pt_out=None, pt_in_ng=None, point_mod=False,
                  pt_flip=None, point_ctx=False, pt_changed=None,
                  input_label=None):
    """Validation panel for ONE tile -- 2x5 grid.

    HEADLINE metric = CHECKPOINT RMSE: residuals of the predicted DEM at the
    LABELLED GROUND POINTS (ASPRS-style assessment against measurements; the
    TIN-interpolated reference cannot contaminate it). The raster suite
    (paper-comparable RMSE + Hoehle & Hoehle robust stats) is reported
    alongside; ground-support strata are hatched, never censored.

      row 1: input projection | predicted | reference GT | SIGNED error
             (+ metrics box, far-GT hatch) | per-pixel THETA field
      row 2: HS pred | HS GT | |error| over hillshade (hatched)
             | checkpoint residual histogram | centre-line profile (+/- theta)

    pt_* per-point arrays (pixel xy, z metres, ground flag, validity);
    gt_dist (H,W) metres to nearest labelled ground sample; ckpt dict +
    ckpt_resid signed residuals (DEM - z) at ground points; theta (h,w)
    metres; theta_used = scalar actually applied for classification (stage 1).
    """
    depth_in = np.asarray(depth_in, np.float32)
    dem_pred = np.asarray(dem_pred, np.float32)
    dem_ref = np.asarray(dem_ref, np.float32)
    H, W = dem_pred.shape
    vmask = None if valid is None else np.asarray(valid, bool)
    e_signed = dem_pred - dem_ref
    e_val = e_signed if vmask is None else np.where(vmask, e_signed, np.nan)
    fin = e_val[np.isfinite(e_val)]
    rst = robust_error_stats(fin) if fin.size else {}
    rmse = rst.get("rmse", float("nan")); cov = (100.0 * fin.size / e_signed.size
                                                 if fin.size else 0.0)

    stack = np.concatenate([dem_pred[np.isfinite(dem_pred)].ravel(),
                            dem_ref[np.isfinite(dem_ref)].ravel()])
    vmin, vmax = ((float(np.percentile(stack, 1)), float(np.percentile(stack, 99)))
                  if stack.size else (0.0, 1.0))
    if vmax - vmin < 0.5:
        c = 0.5 * (vmin + vmax); vmin, vmax = c - 0.25, c + 0.25
    enorm = Normalize(vmin=vmin, vmax=vmax)
    ecmap = _elevation_cmap()
    gfin = dem_ref[np.isfinite(dem_ref)]
    relief = float(np.percentile(gfin, 99) - np.percentile(gfin, 1)) if gfin.size else 1.0
    ve = float(np.clip(12.0 / max(relief, 0.8), 1.5, 20.0))
    far = None
    if gt_dist is not None:
        far = np.asarray(gt_dist, np.float32) > SUPPORT_EDGES[-1]
        if vmask is not None:
            far = far & vmask
        if not far.any():
            far = None

    # display-only masking: error PANELS show pred-GT only where the GT is
    # ground-supported (gt_dist <= the hatch threshold); fabricated-TIN
    # zones render as void grey + hatch instead of dictating the colour
    # scale. The metrics box keeps the FULL raster stats (paper-comp).
    e_disp = e_val if far is None else np.where(far, np.nan, e_val)
    cres_fin = np.array([])
    if ckpt_resid is not None:
        cres_fin = np.asarray(ckpt_resid, np.float64).ravel()
        cres_fin = cres_fin[np.isfinite(cres_fin)]

    def _hatch(ax):
        if far is None:
            return
        ax.contourf(far.astype(float), levels=[0.5, 1.5], colors="none",
                    hatches=["////"])
        ax.contour(far.astype(float), levels=[0.5], colors="#4a4a4a",
                   linewidths=0.6)

    _style()
    fig, axs = plt.subplots(2, 5, figsize=(23.5, 8.6), dpi=165,
                            layout="constrained")
    NEAR = "nearest"

    # ---- (1,1) input projection ----
    dfin = depth_in[np.isfinite(depth_in)]
    dnorm = Normalize(*(np.percentile(dfin, [1, 99]) if dfin.size else (0, 1)))
    axs[0, 0].imshow(hillshade(depth_in, pixel_size, vert_exag=ve), cmap="gray",
                     origin="lower", interpolation=NEAR)
    axs[0, 0].imshow(depth_in, cmap=ecmap, origin="lower", norm=dnorm,
                     alpha=0.60, interpolation=NEAR)
    vl = _void_layer(vmask, depth_in.shape)
    if vl is not None:
        axs[0, 0].imshow(vl, origin="lower", interpolation="nearest")
    axs[0, 0].set_xticks([]); axs[0, 0].set_yticks([])
    axs[0, 0].set_title(input_label or "input projection (lower envelope)")
    cbi = fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=ecmap),
                       ax=axs[0, 0], fraction=0.046, pad=0.02)
    cbi.set_label(f"surface elevation ({units})", fontsize=9)
    cbi.ax.tick_params(labelsize=8)

    # ---- (1,2)(1,3) pred + GT shared scale ----
    for j, (d_, t_) in enumerate(((dem_pred, "predicted DEM"),
                                  (dem_ref, "reference DEM (GT)")), start=1):
        axs[0, j].imshow(hillshade(d_, pixel_size, vert_exag=ve), cmap="gray",
                         origin="lower", interpolation=NEAR)
        axs[0, j].imshow(d_, cmap=ecmap, origin="lower", norm=enorm, alpha=0.60,
                         interpolation=NEAR)
        vl = _void_layer(vmask, d_.shape)
        if vl is not None:
            axs[0, j].imshow(vl, origin="lower", interpolation="nearest")
        axs[0, j].set_xticks([]); axs[0, j].set_yticks([])
        axs[0, j].set_title(t_)
    _scalebar(axs[0, 1], pixel_size)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=enorm, cmap=ecmap),
                      ax=axs[0, 2], fraction=0.046, pad=0.02)
    cb.set_label(f"elevation ({units})", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    # ---- (1,4) signed error + metrics box (checkpoint HEADLINE) ----
    # colour scale anchored to CHECKPOINT residuals (point truth): pixels
    # beyond it saturate into the colorbar arrows instead of compressing
    # the scale around fabricated-GT extremes.
    if cres_fin.size:
        lim = max(float(np.percentile(np.abs(cres_fin), 98)), 0.10)
    else:
        lim = max(float(np.percentile(np.abs(fin), 98)) if fin.size else 0.1,
                  0.10)
    e_ma = np.ma.array(e_signed, mask=~np.isfinite(e_disp))
    ims = axs[0, 3].imshow(e_ma, cmap=_signed_cmap(), origin="lower",
                           norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim),
                           interpolation=NEAR)
    _hatch(axs[0, 3])
    axs[0, 3].set_xticks([]); axs[0, 3].set_yticks([])
    axs[0, 3].set_title("signed error  (pred \u2212 GT)"
                        + ("   [hatch: GT>%gm from ground data]"
                           % SUPPORT_EDGES[-1] if far is not None else ""),
                        fontsize=10.5)
    cbs = fig.colorbar(ims, ax=axs[0, 3], fraction=0.046, pad=0.02,
                       extend="both")
    cbs.set_label(f"error ({units})  red = too high", fontsize=9)
    cbs.ax.tick_params(labelsize=8)
    lines = []
    if ckpt and np.isfinite(ckpt.get("rmse", float("nan"))):
        lines.append(f"CKPT RMSE {ckpt['rmse']:.2f} {units}  "
                     f"(n {ckpt['n']/1000.0:.1f}k gr pts)")
    if rst:
        lines.append(f"med {rst['med']:+.2f}   NMAD {rst['nmad']:.2f}")
        lines.append(f"raster RMSE {rmse:.2f}  (paper-comp)")
    tail = f"valid {cov:.0f}%"
    if gt_dist is not None and fin.size:
        d_ = np.asarray(gt_dist, np.float32)
        d_ = d_[vmask] if vmask is not None else d_.ravel()
        tail = ("supp\u2264%gm %.0f%%  \u00b7  " % (
                SUPPORT_EDGES[0], 100 * (d_ <= SUPPORT_EDGES[0]).mean())) + tail
    lines.append(tail)
    if lines:
        axs[0, 3].text(0.015, 0.985, "\n".join(lines),
                       transform=axs[0, 3].transAxes, va="top", ha="left",
                       fontsize=9, family="DejaVu Sans Mono",
                       bbox=dict(boxstyle="round,pad=0.4", fc="#ffffffd9",
                                 ec="#bbbbbb", lw=0.8))

    # ---- (1,5) per-pixel theta field ----
    axt = axs[0, 4]
    if theta is not None:
        th = np.asarray(theta, np.float32)
        axt.imshow(hillshade(dem_pred, pixel_size, vert_exag=ve), cmap="gray",
                   origin="lower", interpolation=NEAR)
        if theta_range is not None:
            _tvmin, _tvmax = float(theta_range[0]), float(theta_range[1])
        else:
            _tfin = th[np.isfinite(th)]
            _tvmin = float(np.percentile(_tfin, 1)) if _tfin.size else 0.0
            _tvmax = float(np.percentile(_tfin, 99)) if _tfin.size else 1.0
            if _tvmax - _tvmin < 0.05:
                _tvmax = _tvmin + 0.05
        imt = axt.imshow(th, cmap="magma", origin="lower", alpha=0.70,
                         vmin=_tvmin, vmax=_tvmax,
                         interpolation=NEAR)
        vlt = _void_layer(vmask, th.shape) if th.shape == (H, W) else None
        if vlt is not None:
            axt.imshow(vlt, origin="lower", interpolation="nearest")
        cbt = fig.colorbar(imt, ax=axt, fraction=0.046, pad=0.02)
        cbt.set_label(f"\u03b8 ({units})", fontsize=9)
        cbt.ax.tick_params(labelsize=8)
        ttl = (("\u03b8 field (spatial prior)"
               + (" + column ctx" if point_ctx else "")) if point_mod
               else "per-pixel \u03b8 field")
        if theta is not None:
            _rule = ("each point carries its own \u03b8: field + point "
                     "attributes" if point_mod else
                     "classification uses the per-pixel field")
            ttl += (f"\n(field median \u03b8={theta_used:.2f} {units}; "
                    + _rule + ")" if theta_used is not None else "")
        elif theta_used is not None:
            ttl += f"\n(classified with scalar \u03b8={theta_used:.2f} {units})"
        axt.set_title(ttl, fontsize=10.5)
    else:
        if (pt_out is not None and pt_xy is not None
                and pt_valid is not None and pt_ground is not None):
            # GF-classifier mode: the theta panel becomes the per-point
            # decision map -- which points were classified right/wrong.
            _v = np.asarray(pt_valid) > 0.5
            _g = np.asarray(pt_ground) > 0.5
            _po = np.asarray(pt_out, bool)
            _pi = (np.asarray(pt_in_ng, bool) if pt_in_ng is not None
                   else np.zeros_like(_po))
            _cols = np.full(_v.shape, "#B4B2A9", dtype=object)  # ok NG
            _cols[_g & ~_po] = "#1D9E75"                        # ok ground
            _cols[_g & _po] = "#EF9F27"                         # FN cut grd
            _cols[~_g & _pi] = "#E24B4A"                        # FP kept str
            _xyv = np.asarray(pt_xy)
            axt.scatter(_xyv[_v, 0], _xyv[_v, 1], s=2.4,
                        c=list(_cols[_v]), lw=0)
            if pt_changed is not None:
                # ring only MISCLASSIFIED points in changed areas --
                # ringing every changed point drowned the decision
                # colours (canopy/structures are all >1 m above the
                # prior terrain). Capped for legibility.
                _err = (_g & _po) | (~_g & _pi)
                _chv = np.asarray(pt_changed, bool) & _v & _err
                _idx = np.flatnonzero(_chv)
                if len(_idx) > 300:
                    _idx = np.random.default_rng(0).choice(
                        _idx, 300, replace=False)
                if len(_idx):
                    axt.scatter(_xyv[_idx, 0], _xyv[_idx, 1], s=10,
                                facecolors="none",
                                edgecolors="#2AB8C5", lw=0.6,
                                label="error on changed pt")
            _okc = ((_g & ~_po) | (~_g & ~_pi)) & _v
            _oa = 100.0 * _okc.sum() / max(int(_v.sum()), 1)
            _chs = (100.0 * (np.asarray(pt_changed, bool) & _v).sum()
                    / max(int(_v.sum()), 1)
                    if pt_changed is not None else None)
            _t3 = (f"\ncyan ring = error on changed pt "
                   f"(changed {_chs:.0f}% of pts)"
                   if _chs is not None else "")
            axt.set_title(f"GF decisions \u2014 OA {_oa:.1f}\n"
                          f"green ok-G \u00b7 gray ok-NG \u00b7 "
                          f"red kept structure \u00b7 amber cut ground"
                          + _t3, fontsize=9.0)
            axt.set_aspect("equal")
            _H, _W = np.asarray(dem_pred).shape
            # y-up to match the imshow panels (origin="lower");
            # ylim(_H, 0) mirrored this panel vertically vs all
            # the raster views.
            axt.set_xlim(0, _W); axt.set_ylim(0, _H)
        else:
            axt.text(0.5, 0.5, "no \u03b8 field\n(learn_threshold off)",
                     ha="center", va="center", fontsize=10,
                     color="#777777", transform=axt.transAxes)
            axt.set_title("per-pixel \u03b8 field")
    axt.set_xticks([]); axt.set_yticks([])

    # ---- (2,1)(2,2) pure hillshades ----
    for j, (d_, t_) in enumerate(((dem_pred, "HS DEM \u2014 predicted"),
                                  (dem_ref, "HS DEM \u2014 GT"))):
        axs[1, j].imshow(hillshade(d_, pixel_size, vert_exag=ve), cmap="gray",
                         origin="lower", interpolation=NEAR)
        vl = _void_layer(vmask, d_.shape)
        if vl is not None:
            axs[1, j].imshow(vl, origin="lower", interpolation="nearest")
        axs[1, j].set_xticks([]); axs[1, j].set_yticks([])
        axs[1, j].set_title(t_)

    # ---- (2,3) |error| over hillshade ----
    axs[1, 2].imshow(hillshade(dem_pred, pixel_size, vert_exag=ve), cmap="gray",
                     origin="lower", interpolation=NEAR)
    emax = max(float(np.percentile(np.abs(fin), 99)) if fin.size else 0.5, 0.50)
    ime = axs[1, 2].imshow(np.abs(e_disp), cmap=_error_cmap(alpha_floor=0.12),
                           origin="lower",
                           norm=PowerNorm(0.7, vmin=0, vmax=lim),
                           interpolation=NEAR)
    _hatch(axs[1, 2])
    vl = _void_layer(vmask, e_signed.shape)
    if vl is not None:
        axs[1, 2].imshow(vl, origin="lower", interpolation="nearest")
    axs[1, 2].set_xticks([]); axs[1, 2].set_yticks([])
    axs[1, 2].set_title("|error| over hillshade (ground-supported; ckpt-scaled)")
    cbe = fig.colorbar(ime, ax=axs[1, 2], fraction=0.046, pad=0.02,
                       extend="max")
    cbe.set_label(f"|error| ({units})", fontsize=9)
    cbe.ax.tick_params(labelsize=8)

    # ---- (2,4) checkpoint residual histogram (THE headline, visualised) ----
    axh = axs[1, 3]
    if ckpt_resid is not None and np.asarray(ckpt_resid).size:
        r = np.asarray(ckpt_resid, np.float64)
        r = r[np.isfinite(r)]
        q = max(float(np.percentile(np.abs(r), 99)), 0.2)
        axh.hist(np.clip(r, -q, q), bins=61, range=(-q, q),
                 color="#3a7ca5", alpha=0.85)
        axh.axvline(0, color="#333333", lw=1.2)
        crm = float(np.sqrt(np.mean(r * r)))
        cmed = float(np.median(r))
        axh.axvline(cmed, color="#e07a5f", lw=1.4, ls="--",
                    label=f"median {cmed:+.2f}")
        axh.plot([], [], " ", label=f"RMSE {crm:.2f} {units}")
        axh.plot([], [], " ", label=f"n = {r.size}")
        axh.legend(frameon=False, fontsize=9, loc="upper right")
        axh.set_xlabel(f"DEM \u2212 z at ground points ({units})")
        axh.set_ylabel("points")
        axh.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            axh.spines[sp].set_visible(False)
    else:
        axh.text(0.5, 0.5, "no ground checkpoints\nin this crop", ha="center",
                 va="center", fontsize=10, color="#777777",
                 transform=axh.transAxes)
        axh.set_xticks([]); axh.set_yticks([])
    axh.set_title("checkpoint residuals (ground pts)")

    # ---- (2,5) centre-line profile with +/- theta band ----
    r0 = H // 2
    xs_m = np.arange(W) * pixel_size
    axp = axs[1, 4]
    # break the profile lines over no-data columns -- drawing the unconstrained
    # prediction across voids looks like a huge error that no metric counts
    gt_row = dem_ref[r0, :].astype(np.float64).copy()
    pr_row = dem_pred[r0, :].astype(np.float64).copy()
    if vmask is not None:
        vrow = vmask[r0, :]
        gt_row[~vrow] = np.nan
        pr_row[~vrow] = np.nan
    # GT is also meaningless where the TIN is stretched far from any ground
    # measurement (same criterion as the error-map hatch): break the GT line
    # there and grey the span, but keep the prediction -- it is real output.
    farrow = None
    if gt_dist is not None:
        # the 16 m hatch edge under-masks here: within its collar the TIN
        # is still a stretched shelf. Along a 1-px line, GT is only locally
        # constrained within the FIRST strata edge beyond the immediate one
        # (SUPPORT_EDGES[1] = 4 m, an existing project constant).
        farrow = np.asarray(gt_dist, np.float32)[r0, :] > SUPPORT_EDGES[1]
        if farrow.any():
            gt_row[farrow] = np.nan
            _in = False
            for _j in range(W + 1):
                _f = farrow[_j] if _j < W else False
                if _f and not _in:
                    _a = _j; _in = True
                elif _in and not _f:
                    axp.axvspan(_a * pixel_size, _j * pixel_size,
                                color="#888888", alpha=0.12, lw=0)
                    _in = False
    thr_row = None
    if theta is not None:
        th = np.asarray(theta, np.float32)
        if th.shape == (H, W):
            thr_row = th[r0, :]
    if thr_row is None and theta_used is not None:
        thr_row = np.full(W, float(theta_used), np.float32)
    if thr_row is not None:
        thr_row = np.asarray(thr_row, np.float64).copy()
        if farrow is not None and farrow.any():
            thr_row[farrow] = np.nan
        _blab = ("\u00b1\u03b8 field (prior)" if point_mod
                 else "\u00b1\u03b8 band")
        _band_ok = (np.isfinite(thr_row).any() and float(
            np.nanmax(np.abs(thr_row))) < 50.0)
        if _band_ok:  # classifier mode stores sentinel thresholds
            axp.fill_between(xs_m, pr_row - thr_row,
                             pr_row + thr_row, color="#c0392b",
                             alpha=0.13, lw=0, label=_blab)
    axp.plot(xs_m, gt_row, color="#444444", lw=1.8, label="GT DEM")
    axp.plot(xs_m, pr_row, color="#c0392b", lw=1.6, ls="--",
             label="predicted")
    if pt_xy is not None and pt_z is not None:
        pt_xy = np.asarray(pt_xy, np.float32)
        pt_z = np.asarray(pt_z, np.float32)
        ok = np.isfinite(pt_z) & np.isfinite(pt_xy).all(1)
        if pt_valid is not None:
            ok &= np.asarray(pt_valid, np.float32) > 0.5
        band = max(2.0, H / 40.0)
        ok &= np.abs(pt_xy[:, 1] - r0) <= band
        g = (np.asarray(pt_ground, np.float32) > 0.5) if pt_ground is not None \
            else np.zeros(ok.shape, bool)
        po = (np.asarray(pt_out, bool) if pt_out is not None
              else np.zeros(ok.shape, bool))
        pin_ = (np.asarray(pt_in_ng, bool) if pt_in_ng is not None
                else np.zeros(ok.shape, bool))
        for sel, col, lab in ((ok & g & ~po, _GROUND_C, "ground pts"),
                              (ok & ~g, _NONGND_C, "non-ground pts")):
            if sel.any():
                axp.scatter(pt_xy[sel, 0] * pixel_size, pt_z[sel], s=4,
                            c=col, alpha=0.75, lw=0, label=lab, zorder=3)
        sel = ok & g & po
        if sel.any():       # ground points OUTSIDE their personal theta
            axp.scatter(pt_xy[sel, 0] * pixel_size, pt_z[sel], s=14,
                        facecolors="none", edgecolors=_GROUND_C,
                        alpha=0.95, lw=0.8,
                        label="ground misclassified (cut)", zorder=4)
        sel = ok & ~g & pin_
        if sel.any():       # non-ground points INSIDE their personal theta
            axp.scatter(pt_xy[sel, 0] * pixel_size, pt_z[sel], s=14,
                        facecolors="none", edgecolors=_NONGND_C,
                        alpha=0.95, lw=0.8,
                        label="non-ground misclassified (kept)",
                        zorder=4)
        if pt_flip is not None:
            fl = ok & np.asarray(pt_flip, bool)
            if fl.any():
                axp.scatter(pt_xy[fl, 0] * pixel_size, pt_z[fl], s=18,
                            facecolors="none", edgecolors="#8e44ad",
                            marker="D", alpha=0.95, lw=0.9,
                            label=f"context flipped ({int(fl.sum())})",
                            zorder=5)
    axp.set_xlim(0, xs_m[-1] if W > 1 else 1)
    axp.set_xlabel("distance along profile (m)")
    axp.set_ylabel(f"elevation ({units})")
    axp.set_title("centre-line profile")
    axp.grid(alpha=0.25, lw=0.6)
    axp.legend(frameon=False, fontsize=8.5, loc="best", markerscale=2.2)
    for sp in ("top", "right"):
        axp.spines[sp].set_visible(False)
    for ax_ in (axs[0, 1], axs[0, 2]):
        ax_.axhline(r0, color="#3aa0ff", lw=1.1, ls=(0, (6, 4)), alpha=0.9)

    if title:
        fig.suptitle(title)
    if out_path:
        fig.savefig(out_path, bbox_inches="tight", dpi=165); plt.close(fig)
    return {"rmse": rmse, "ckpt_rmse": (ckpt or {}).get("rmse", float("nan"))}


def category_rmse_bar(stats_by_scene: dict, out_path=None,
                      title="Validation DTM RMSE by OpenGF scene"):
    """stats_by_scene: {scene_name: {'rmse':..,'p95':..}}. Clean bar chart."""
    names = list(stats_by_scene.keys())
    rmse = [stats_by_scene[n]["rmse"] for n in names]
    p95 = [stats_by_scene[n].get("p95", np.nan) for n in names]
    x = np.arange(len(names))
    _style()
    fig, ax = plt.subplots(figsize=(max(7, len(names) * 1.0), 4.4), dpi=200)
    ax.bar(x - 0.2, rmse, 0.4, label="RMSE", color="#3a7ca5")
    ax.bar(x + 0.2, p95, 0.4, label="p95 |err|", color="#e07a5f", alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("metres"); ax.set_title(title)
    ax.grid(axis="y", alpha=0.25); ax.legend(frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for i, v in enumerate(rmse):
        ax.text(i - 0.2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, bbox_inches="tight"); plt.close(fig)
    return out_path
