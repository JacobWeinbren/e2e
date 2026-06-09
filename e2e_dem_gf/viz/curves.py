"""Training/validation curves rendered from the run's CSV files.

Driven purely by the on-disk CSVs (step_losses.csv, val_metrics.csv) so they
can be (re)rendered at any time, including after training:

    python -m e2e_dem_gf.viz.curves /root/runs/e2e_dem_gf
"""
from __future__ import annotations
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

_SCENE_COLS = ["#3a7ca5", "#e07a5f", "#7a9a5a", "#9467bd", "#8c564b"]


def _style():
    plt.rcParams.update({
        "font.size": 11, "font.family": "DejaVu Sans",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.titlesize": 12.5, "figure.titlesize": 15,
        "figure.titleweight": "semibold"})


def _ema(x, alpha=0.02):
    x = np.asarray(x, float)
    if x.size == 0:
        return x
    y = np.empty_like(x); y[0] = x[0]
    for i in range(1, x.size):
        y[i] = (1 - alpha) * y[i - 1] + alpha * x[i]
    return y


def _read_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return rows


def plot_training_curves(step_csv, out_png):
    rows = _read_csv(step_csv)
    if not rows:
        return None
    step = np.array([float(r["step"]) for r in rows])
    # restarts re-begin the step counter; keep the LAST monotonic run so the
    # curves reflect the current training rather than interleaving two runs
    cut = 0
    for i in range(1, step.size):
        if step[i] <= step[i - 1] - 1:
            cut = i
    step = step[cut:]
    cols = {k: np.array([float(r[k]) for r in rows[cut:]])
            for k in ("rec", "adv", "lam", "D")}

    _style()
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.0), dpi=160,
                            layout="constrained")
    spec = [("rec", "reconstruction (multiscale Charbonnier)", True),
            ("adv", "generator adversarial", False),
            ("lam", "adaptive \u03bb (Eq. 8, clamp 3.5)", False),
            ("D", "discriminator hinge loss", False)]
    for ax, (k, t, logy) in zip(axs.ravel(), spec):
        ax.plot(step, cols[k], color="#9bb7cf", lw=0.7, alpha=0.7)
        ax.plot(step, _ema(cols[k]), color="#1f4e79", lw=2.0, label="EMA")
        ax.set_title(t); ax.set_xlabel("step"); ax.grid(alpha=0.25, lw=0.6)
        if logy and (cols[k] > 0).all():
            ax.set_yscale("log")
        if k == "D":
            ax.axhline(2.0, color="#888888", ls=":", lw=1.2)
            ax.text(0.99, 2.0, " D(real)=D(fake) ", color="#666666",
                    fontsize=8.5, ha="right", va="bottom",
                    transform=ax.get_yaxis_transform())
        if k == "lam":
            ax.axhline(3.5, color="#888888", ls=":", lw=1.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("training losses (per-step samples + EMA)")
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    return out_png


def _ckpt_curves(val_tiles_dir):
    """epoch -> {scene: pooled ckpt RMSE (m), 'ALL': pooled overall} from
    val_tiles/ep_*.csv. Pooling is sqrt(sum n*r^2 / sum n) over tiles --
    the proper point-weighted aggregate of per-tile checkpoint RMSE."""
    import glob
    import re
    out = {}
    for fp in sorted(glob.glob(str(Path(val_tiles_dir) / "ep_*.csv"))):
        m = re.search(r"ep_(\d+)\.csv$", fp)
        if not m:
            continue
        agg = {}
        for r in _read_csv(fp):
            try:
                n = float(r.get("ckpt_n", 0) or 0)
                rm = float(r.get("ckpt_rmse_m", "nan"))
            except (TypeError, ValueError):
                continue
            if n <= 0 or not np.isfinite(rm):
                continue
            for key in (r.get("scene", "?"), "ALL"):
                a = agg.setdefault(key, [0.0, 0.0])
                a[0] += n * rm * rm
                a[1] += n
        if agg:
            out[int(m.group(1))] = {k: float(np.sqrt(s / nn))
                                    for k, (s, nn) in agg.items() if nn > 0}
    return out


def plot_val_curves(val_csv, out_png):
    rows = _read_csv(val_csv)
    if not rows:
        return None
    ep = np.array([float(r["epoch"]) for r in rows])
    o = np.argsort(ep); rows = [rows[i] for i in o]; ep = ep[o]

    def col(k):
        return np.array([float(r[k]) if r.get(k) not in (None, "",)
                         else np.nan for r in rows])


    _style()
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160,
                            layout="constrained")
    ax = axs[0]
    ax.plot(ep, col("rmse_mean"), "-o", color="#1f4e79", lw=2, ms=4,
            label="tile-mean")
    ax.plot(ep, col("rmse_median"), "-o", color="#3a7ca5", lw=1.6, ms=3.5,
            label="tile-median")
    ax.plot(ep, col("rmse_p90"), "-o", color="#e07a5f", lw=1.6, ms=3.5,
            label="tile-p90")
    ck = _ckpt_curves(Path(val_csv).parent / "val_tiles")
    if ck:
        eps_ck = sorted(ck)
        xs = [e for e in eps_ck if "ALL" in ck[e]]
        ax.plot(xs, [ck[e]["ALL"] for e in xs], "-o", color="#444444",
                lw=1.8, ms=3.5, label="checkpoint ALL")
        scenes = sorted({s for d in ck.values() for s in d
                         if s != "ALL"})
        for i, sk in enumerate(scenes):
            xs = [e for e in eps_ck if sk in ck[e]]
            ax.plot(xs, [ck[e][sk] for e in xs], ls="--", lw=1.2,
                    ms=2.5, marker="o",
                    color=_SCENE_COLS[i % len(_SCENE_COLS)],
                    alpha=0.85, label=sk + " (ckpt)")
    ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (m)")
    ax.set_title("validation RMSE: raster percentiles + checkpoint (m)")
    ax.grid(alpha=0.25, lw=0.6); ax.legend(frameon=False, fontsize=8.5, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = axs[1]
    ax.plot(ep, col("OA"), "-o", color="#1f4e79", lw=2, ms=4, label="OA")
    ax.plot(ep, col("mIoU"), "-o", color="#3a7ca5", lw=1.8, ms=4, label="mIoU")
    ax.plot(ep, col("macro_OA"), "--o", color="#e07a5f", lw=1.6, ms=3.5,
            label="macro OA")
    ax.plot(ep, col("macro_mIoU"), "--o", color="#9467bd", lw=1.6, ms=3.5,
            label="macro mIoU")
    ax.set_xlabel("epoch"); ax.set_ylabel("%")
    ax.set_title("validation classification (operative GF rule)")
    ax.grid(alpha=0.25, lw=0.6); ax.legend(frameon=False, fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.suptitle("validation metrics by epoch")
    fig.savefig(out_png, bbox_inches="tight"); plt.close(fig)
    return out_png


if __name__ == "__main__":
    import sys
    run = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    a = plot_training_curves(run / "step_losses.csv", run / "curves_train.png")
    b = plot_val_curves(run / "val_metrics.csv", run / "curves_val.png")
    print("wrote:", a, b)
