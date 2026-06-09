"""Point-based validation panel for the P2P MeanFlow variant (CHANGES #52).

Everything is rendered from POINTS -- no model raster anywhere: input cloud,
per-point predicted terrain (z - dz_hat), signed point error vs the GT TIN
sampled at the same points, the native GF rule |dz_hat| < tau, the error
histogram, and a centre-strip profile.
"""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def p2p_val_panel(out_path, title, xy, pz, dem_pt, gt_pt, gg, pv, tau,
                  pixel_size=0.5):
    v = pv > 0.5
    x, y = xy[:, 0], xy[:, 1]
    e = (dem_pt - gt_pt) if gt_pt is not None else np.full_like(pz, np.nan)
    fin = v & np.isfinite(e)
    rmse = float(np.sqrt(np.mean(e[fin] ** 2))) if fin.any() else float("nan")
    med = float(np.median(e[fin])) if fin.any() else float("nan")
    nmad = (1.4826 * float(np.median(np.abs(e[fin] - med)))
            if fin.any() else float("nan"))
    dz_hat = pz - dem_pt
    pred_g = np.abs(dz_hat) < tau
    lab_g = gg > 0.5

    fig, axs = plt.subplots(2, 3, figsize=(19, 11), dpi=110,
                            layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="semibold")

    def _sc(ax, c, ttl, cmap, vmin=None, vmax=None, cbar="m"):
        s = ax.scatter(x[v], y[v], c=c[v], s=2.0, cmap=cmap,
                       vmin=vmin, vmax=vmax, linewidths=0)
        ax.set_title(ttl); ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(s, ax=ax, shrink=0.8, label=cbar)

    zlo, zhi = (np.percentile(pz[v], [1, 99]) if v.any() else (0, 1))
    _sc(axs[0, 0], pz, "input points (z)", "viridis", zlo, zhi)
    _sc(axs[0, 1], dem_pt, "predicted terrain @ points (z \u2212 \u0394\u1e91)",
        "viridis", zlo, zhi)
    el = max(1.0, 2.0 * (nmad if np.isfinite(nmad) else 1.0))
    _sc(axs[0, 2], np.where(np.isfinite(e), e, 0.0),
        f"signed point error vs GT  (RMSE {rmse:.2f}  med {med:+.2f}  "
        f"NMAD {nmad:.2f} m)", "RdBu_r", -el, el)

    ax = axs[1, 0]
    cls = np.full(x.shape, 3)
    cls[v & lab_g & pred_g] = 0      # ground correct
    cls[v & ~lab_g & ~pred_g] = 1    # non-ground correct
    cls[v & ~lab_g & pred_g] = 2     # FP: kept structure as ground
    cls[v & lab_g & ~pred_g] = 3     # FN: cut real ground
    cols = np.array(["#1D9E75", "#B4B2A9", "#E24B4A", "#EF9F27"])
    oa = (100.0 * float((pred_g == lab_g)[v].mean())) if v.any() else 0.0
    ax.scatter(x[v], y[v], c=cols[cls[v]], s=2.0, linewidths=0)
    ax.set_title(f"GF rule |\u0394\u1e91| < {tau:.2f} m \u2014 OA {oa:.2f} "
                 f"(green ok-G, gray ok-NG, red FP, amber FN)")
    ax.set_aspect("equal"); ax.invert_yaxis()
    ax.set_xticks([]); ax.set_yticks([])

    ax = axs[1, 1]
    if fin.any():
        ax.hist(np.clip(e[fin], -20, 20), bins=120, color="#3a7ca5")
        ax.axvline(0, color="#888", lw=1, ls=":")
        ax.axvline(med, color="#D85A30", lw=1.4, ls="--",
                   label=f"median {med:+.2f}")
        ax.legend(frameon=False)
    ax.set_title("point error histogram (m)")
    ax.set_xlabel("terrain@pt \u2212 GT@pt (m)"); ax.set_ylabel("points")

    ax = axs[1, 2]
    ym = np.median(y[v]) if v.any() else 0.0
    st = v & (np.abs(y - ym) < 2.0)
    if st.any():
        o = np.argsort(x[st])
        xs = x[st][o] * pixel_size
        ax.scatter(xs, pz[st][o], s=6,
                   c=np.where(lab_g[st][o], "#EF9F27", "#5DCAA5"),
                   linewidths=0, label="returns (gold = ground lbl)")
        if gt_pt is not None:
            ax.plot(xs, gt_pt[st][o], color="black", lw=1.4, label="GT TIN")
        ax.plot(xs, dem_pt[st][o], color="#D85A30", lw=1.2, ls="--",
                label="predicted terrain")
        ax.legend(frameon=False, fontsize=9)
    ax.set_title("centre-strip profile (per-point)")
    ax.set_xlabel("along x (m)"); ax.set_ylabel("z (m)")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
