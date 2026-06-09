"""Sanity-check the radiometry input channels (intensity, return count) in the
CACHED dataset, and -- given a checkpoint -- whether the trained model actually
USES them.

Two failure surfaces, two parts:

A. DATA: per-scene statistics of each input channel straight out of the same
   DEMTileDataset the trainer uses. Expected by construction
   (e2e_dem_gf/data/radiometry.py): intensity is a robust z-score clipped to
   [-1, 1] (median ~0, NOT constant, modest saturation); returns is
   (clamp(n,1,5)-1)/4 in [0, 1] (mass at 0 = single return, a multi-return
   tail that is larger in vegetated scenes). Red flags are printed.

B. MODEL: channel-shuffle ablation. Each radiometry channel is spatially
   permuted (marginal distribution preserved, spatial information destroyed)
   and the DEM re-predicted; the mean |dDEM| and the checkpoint-RMSE delta
   say whether the channel is load-bearing. Plus first-conv per-channel
   weight norms as a quick corroborating indicator.

Run alongside training (reads the cache read-only; --device cpu avoids GPU
contention):

    python scripts/09_check_radiometry.py --config configs/defra.yaml \
        --ckpt /root/runs/e2e_dem_gf/last.pt --device cpu
"""
from __future__ import annotations
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

CHAN = {0: "depth", 1: "intensity", 2: "returns"}


def shuffle_channel(x: torch.Tensor, c: int, rng: np.random.Generator):
    """Spatially permute channel c of (C,H,W): keeps the marginal value
    distribution, destroys all spatial information."""
    y = x.clone()
    flat = y[c].reshape(-1)
    idx = torch.from_numpy(rng.permutation(flat.numel()))
    y[c] = flat[idx].reshape(y[c].shape)
    return y


def chan_stats(vals: np.ndarray) -> dict:
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size),
            "min": float(v.min()), "p1": float(np.percentile(v, 1)),
            "p50": float(np.percentile(v, 50)),
            "p99": float(np.percentile(v, 99)), "max": float(v.max()),
            "std": float(v.std()),
            "zero": float(np.mean(v == 0.0)),
            "sat": float(np.mean(np.abs(v) >= 0.999))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="checkpoint for the usage probe (part B); omit for "
                         "data-only checks")
    ap.add_argument("--per-scene", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    P, tr = cfg["paths"], cfg["train"]
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    from e2e_dem_gf.data.dataset import DEMTileDataset
    from e2e_dem_gf.model.threshold_head import sample_raster

    # ---- stratified tile sample from the manifest ----
    by_scene = defaultdict(list)
    for r in csv.DictReader(open(P["manifest"])):
        by_scene[r.get("scene_name") or str(r.get("scene", "?"))].append(
            r["tile_id"])
    picks, scene_of = [], {}
    for sn in sorted(by_scene):
        ids = by_scene[sn]
        sel = rng.choice(len(ids), min(args.per_scene, len(ids)),
                         replace=False)
        for k in sel:
            picks.append(ids[int(k)])
            scene_of[ids[int(k)]] = sn
    print(f"[check] {len(picks)} tiles across {len(by_scene)} scenes "
          f"(seed {args.seed})")

    ds = DEMTileDataset(P["prep_root"], picks,
                        pixel_size=cfg["projection"]["pixel_size"],
                        out_size=tr["out_size"], n_points=tr["n_points"],
                        emit_support=False, augment=False,
                        drop_page_cache="never",
                        radiometry=cfg["model"].get("generator_radiometry",
                                                    True),
                        cover_dilate_m=cfg.get("infer", {})
                                          .get("cover_dilate_m", 5.0))

    # ---- part A: data stats ----
    pool = defaultdict(lambda: defaultdict(list))   # scene -> chan -> vals
    void_pool = defaultdict(lambda: defaultdict(list))
    corr_pool = defaultdict(list)
    samples = []
    for i in range(len(ds)):
        smp = ds[i]
        sn = scene_of.get(smp["tile_id"], "?")
        x = smp["input"].numpy()                    # (C,H,W)
        gm = smp["gt_mask"].numpy()[0] > 0.5        # point coverage
        if x.shape[0] < 3:
            print("[check] radiometry channels are DISABLED in this config "
                  "(in_ch < 3) -- nothing to verify."); return
        stride = max(1, x.shape[1] * x.shape[2] // 20000)
        for c in CHAN:
            pool[sn][c].append(x[c].reshape(-1)[::stride])
            void_pool[sn][c].append(x[c][~gm][::max(1, stride // 4)])
        fi = np.isfinite(x[0]) & np.isfinite(x[1])
        if fi.sum() > 100:
            corr_pool[sn].append(float(np.corrcoef(
                x[0][fi].ravel(), x[1][fi].ravel())[0, 1]))
        samples.append(smp)

    print("\n=== A. dataset channel statistics "
          "(expected: intensity in [-1,1], median ~0; "
          "returns in [0,1], mass at 0 = single return) ===")
    hdr = (f"{'scene':22s} {'chan':9s} {'p1':>6} {'p50':>6} {'p99':>6} "
           f"{'std':>6} {'%zero':>6} {'%sat':>6}")
    print(hdr)
    flags = []
    multi_share = {}
    for sn in sorted(pool):
        for c in CHAN:
            st = chan_stats(np.concatenate(pool[sn][c]))
            if st["n"] == 0:
                flags.append(f"{sn}/{CHAN[c]}: NO finite values"); continue
            print(f"{sn:22s} {CHAN[c]:9s} {st['p1']:6.2f} {st['p50']:6.2f} "
                  f"{st['p99']:6.2f} {st['std']:6.3f} "
                  f"{100 * st['zero']:6.1f} {100 * st['sat']:6.1f}")
            if c > 0 and st["std"] < 1e-4:
                flags.append(f"{sn}/{CHAN[c]}: CONSTANT (std~0) -- channel "
                             f"extraction is broken")
            if c == 1 and st["sat"] > 0.30:
                flags.append(f"{sn}/intensity: {100*st['sat']:.0f}% saturated"
                             f" at +/-1 -- normalisation stats look wrong")
        rv = np.concatenate(pool[sn][2])
        multi_share[sn] = float(np.mean(rv[np.isfinite(rv)] > 0.0))
        cc = np.mean(corr_pool[sn]) if corr_pool[sn] else float("nan")
        vi = np.concatenate(void_pool[sn][1]) if void_pool[sn][1] else \
            np.array([])
        print(f"{'':22s} multi-return share={100*multi_share[sn]:.1f}%   "
              f"corr(depth,intensity)={cc:+.2f}   "
              f"intensity@voids p50="
              f"{np.median(vi[np.isfinite(vi)]) if vi.size else float('nan'):.2f}")
        if np.isfinite(cc) and abs(cc) > 0.90:
            flags.append(f"{sn}: |corr(depth,intensity)|={abs(cc):.2f} -- "
                         f"channels may be duplicated")
    if len(multi_share) >= 2:
        lo, hi = min(multi_share.values()), max(multi_share.values())
        print(f"\nmulti-return share spread across scenes: "
              f"{100*lo:.1f}% .. {100*hi:.1f}% "
              f"(vegetated scenes should sit clearly above urban; a flat "
              f"spread means the field is not being read per-tile)")
    print("\nFLAGS: " + ("; ".join(flags) if flags else
                          "none -- data side looks sensible"))

    # ---- part B: usage probe ----
    if not args.ckpt:
        print("\n(no --ckpt: skipped the model-usage probe)"); return
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    use_radio = cfg["model"].get("generator_radiometry", True)
    model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"],
                     learn_threshold=cfg["model"]["learn_threshold"],
                     theta_min=cfg["model"]["theta_min"],
                     theta_max=cfg["model"]["theta_max"],
                     in_ch=3 if use_radio else 1).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()
    ep = ck.get("epoch", "?")
    print(f"\n=== B. model-usage probe (ckpt epoch {ep}; channel-shuffle "
          f"ablation over {len(samples)} tiles) ===")

    # first-conv per-channel weight norms (corroborating indicator)
    fc = next(m for m in model.gen.modules()
              if isinstance(m, torch.nn.Conv2d) and m.in_channels >= 3)
    wn = [float(fc.weight[:, c].norm()) for c in range(3)]
    print("first-conv weight norm per channel: "
          + "  ".join(f"{CHAN[c]}={wn[c]:.3f}" for c in range(3)))

    agg = defaultdict(lambda: defaultdict(list))
    with torch.no_grad():
        for smp in samples:
            sn = scene_of.get(smp["tile_id"], "?")
            x = smp["input"][None].to(dev)
            zt = smp["ztop"][None].to(dev)
            xy = smp["xy_pix"][None].to(dev)
            pz = smp["pz"][None].to(dev)
            gg = smp["gt_ground"][None].to(dev)
            pv = smp["pt_valid"][None].to(dev)
            gm = smp["gt_mask"][None].to(dev) > 0.5

            def run(xin):
                Y = model.gen(xin)["Y"].float()
                dem = (Y + 1.0) * zt.view(-1, 1, 1, 1) / 2.0
                dp = sample_raster(dem, xy)
                sel = (gg > 0.5) & (pv > 0.5)
                res = (dp - pz)[sel]
                rm = float(torch.sqrt((res ** 2).mean())) if res.numel() \
                    else float("nan")
                return dem, rm

            dem0, rm0 = run(x)
            for tag, chans in (("intensity", (1,)), ("returns", (2,)),
                               ("both", (1, 2))):
                xp = x[0].cpu()
                for c in chans:
                    xp = shuffle_channel(xp, c, rng)
                demp, rmp = run(xp[None].to(dev))
                dd = (demp - dem0).abs()[gm].mean()
                agg[sn][tag + "_dDEM_cm"].append(100.0 * float(dd))
                agg[sn][tag + "_dckpt_cm"].append(100.0 * (rmp - rm0))

    print(f"{'scene':22s} {'shuffled':10s} {'mean|dDEM|':>11} "
          f"{'d ckptRMSE':>11}")
    tot = defaultdict(list)
    for sn in sorted(agg):
        for tag in ("intensity", "returns", "both"):
            dd = float(np.mean(agg[sn][tag + "_dDEM_cm"]))
            dr = float(np.nanmean(agg[sn][tag + "_dckpt_cm"]))
            tot[tag + "_dd"].append(dd); tot[tag + "_dr"].append(dr)
            print(f"{sn:22s} {tag:10s} {dd:9.1f}cm {dr:+9.1f}cm")
    print("\nreading: |dDEM| ~0 AND d ckptRMSE ~0 for a channel means the "
          "trained model ignores it (the deviation is not contributing); "
          "a clearly positive d ckptRMSE means the channel is load-bearing "
          "for accuracy. Expect 'returns' to matter most in vegetated "
          "scenes and 'intensity' around water/roads.")


if __name__ == "__main__":
    main()
