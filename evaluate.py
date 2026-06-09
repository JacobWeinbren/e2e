"""Evaluate per OpenGF scene category on the validation split.

For each val tile: run tiled inference + seam-free merge, classify, and
score against the class-2-derived GT (OA, IoU1/2, DEM RMSE/p95). Aggregate
by scene category, write metrics_val.{json,csv}, a per-scene RMSE bar, and
a clean DTM-error-by-height figure for a representative tile of each scene.

Run:  python evaluate.py --config configs/defra.yaml --ckpt .../last.pt
"""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import yaml

from e2e_dem_gf.model.e2e_model import E2EDEMGF
from e2e_dem_gf.model.projection import ProjectionConfig
from e2e_dem_gf.gf.infer import infer_scene
from e2e_dem_gf.utils.metrics import classification_metrics, dem_error_stats
from e2e_dem_gf.viz.dtm_error import dtm_error_figure, category_rmse_bar
from e2e_dem_gf.utils.metrics import (robust_error_stats, checkpoint_stats,
                                      ground_support_dist, support_strata,
                                      SUPPORT_EDGES)
from e2e_dem_gf.data.gt_dtm import coverage_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); P = cfg["paths"]; dev = a.device
    proj = ProjectionConfig(pixel_size=cfg["projection"]["pixel_size"],
                            rho=cfg["projection"]["rho"])
    fig_dir = Path(P["out_dir"]) / "figs"; fig_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    from e2e_dem_gf.model.e2e_model import build_e2e_model
    model = build_e2e_model(cfg, dev)   # single source of truth w/ train.py
    model.load_state_dict(ck["model"], strict=False); model.eval()

    scene_of = {}
    for line in csv.DictReader(open(P["manifest"])):
        # Read the authoritative scene_name column directly. Re-deriving the name
        # from the integer 'scene' via scene_name() used the 1-indexed 9-class
        # heuristic scheme, which is off-by-one/wrong for the default learned
        # 4-class labels (0-indexed). train.py was fixed the same way; this keeps
        # the per-scene RMSE table labelled consistently with training.
        scene_of[line["tile_id"]] = line.get("scene_name") or str(line.get("scene", "?"))
    val = json.loads(Path(P["split_json"]).read_text())["val"]

    agg = defaultdict(lambda: defaultdict(list)); per_tile = []
    seen_fig = set()
    # for the theta sweep (paper Table VII): collect per-point residuals + GT
    # labels + the learned per-point theta, grouped by scene. Reused so the
    # sweep costs no extra inference.
    sweep_resid = defaultdict(list); sweep_gtng = defaultdict(list)
    sweep_thpp = defaultdict(list); sweep_thpt = defaultdict(list)
    try:
        from tqdm import tqdm
        _val_iter = tqdm(val, desc="evaluating", unit="tile", dynamic_ncols=True)
    except Exception:
        _val_iter = val
    for tid in _val_iter:
        d = Path(P["prep_root"]) / tid
        if not (d / "pts.npz").exists():
            continue
        z = np.load(d / "pts.npz"); xyz = z["xyz"].astype(np.float64)
        gt_ng = (z["labels"] == 1)
        inten = z["intensity"] if "intensity" in z.files else None
        nret = z["number_of_returns"] if "number_of_returns" in z.files else None
        res = infer_scene(model, xyz, proj, device=dev,
                          tile_m=cfg["infer"]["tile_m"],
                          overlap_m=cfg["infer"]["overlap_m"],
                          intensity=inten, n_returns=nret,
                          theta_scalar=cfg["infer"]["theta_scalar"])
        if res.get("theta_pt") is not None:
            sweep_thpt[scene_of.get(tid, "?")].append(res["theta_pt"])
        cm = classification_metrics(res["pred_ng"], gt_ng)
        s_ = scene_of.get(tid, "?"); sn_ = s_
        sweep_resid[sn_].append(res["resid"]); sweep_gtng[sn_].append(gt_ng)
        if res.get("theta_pp") is not None:
            sweep_thpp[sn_].append(res["theta_pp"])
        ref = np.load(d / "gt_dem_full.npy")
        H = min(ref.shape[0], res["dem"].shape[0]); W = min(ref.shape[1], res["dem"].shape[1])
        # valid = finite GT AND point-supported (exclude no-return voids whose GT
        # is only TIN interpolation -- scoring them inflates RMSE meaninglessly).
        cover = coverage_mask(xyz, (0.0, 0.0), proj.pixel_size, ref.shape[0],
                              ref.shape[1], dilate_m=cfg["infer"].get("cover_dilate_m", 5.0))
        # interior-of-coverage: erode the dilated cover back by dilate_m so
        # the swath-edge ribbon (TIN hull stretching + filled input) is not
        # scored as model error. OpenGF tiles are fully covered, so this also
        # improves comparability with the paper's raster RMSE.
        from scipy.ndimage import distance_transform_edt as _edt
        _dil = float(cfg["infer"].get("cover_dilate_m", 5.0))
        inner = _edt(cover, sampling=proj.pixel_size) >= _dil
        valid = np.isfinite(ref[:H, :W]) & (cover & inner)[:H, :W]
        de = dem_error_stats(res["dem"][:H, :W], ref[:H, :W], valid)
        # ---- standards suite at FULL resolution (utils/metrics.py) ----
        e_full = (res["dem"][:H, :W] - ref[:H, :W])[valid]
        rb = robust_error_stats(e_full)
        for k in ("med", "nmad", "q95", "bias"):
            de[k] = rb.get(k, float("nan"))
        # CHECKPOINT residuals: DEM minus measured z at LABELLED GROUND points
        # (the headline -- no interpolated truth anywhere in the comparison)
        ck = checkpoint_stats(res["resid"], sel=~gt_ng)
        de["ckpt_rmse"] = ck["rmse"]; de["ckpt_n"] = ck["n"]
        de["ckpt_med"] = ck["med"]
        _ra = np.abs(np.asarray(res["resid"], np.float64)[~gt_ng])
        _ra = _ra[np.isfinite(_ra)]
        # tail share: ground checkpoints the DEM disagrees with by >2 m --
        # on EA data these cluster on mislabeled structures (roofs/decks
        # classified as ground), where the model is typically CORRECT.
        de["ckpt_tail2"] = float(np.mean(_ra > 2.0)) if _ra.size else float("nan")
        # ---- low-vegetation carpet probe ----
        # SIGNED residual (DEM - z) at ground points, split by return count:
        # single-return ground ~= hard open surfaces (reliable labels);
        # multi-return ground ~= vegetation-involved. The median GAP between
        # the strata measures any vegetation-induced bias (model riding on
        # low veg / label carpet) that label-trusting metrics cannot see --
        # the labels themselves carry the same carpet.
        if n_returns is not None:
            _gxp = np.clip((xyz[:, 0] / proj.pixel_size).astype(int),
                           0, res["dem"].shape[1] - 1)
            _gyp = np.clip((xyz[:, 1] / proj.pixel_size).astype(int),
                           0, res["dem"].shape[0] - 1)
            _sres = res["dem"][_gyp, _gxp] - xyz[:, 2]   # + = DEM above point
            _g = ~gt_ng
            _g1 = _g & (np.asarray(n_returns) <= 1)
            _gm = _g & (np.asarray(n_returns) >= 2)
            de["ckpt_med_hard"] = (float(np.median(_sres[_g1]))
                                   if _g1.any() else float("nan"))
            de["ckpt_med_veg"] = (float(np.median(_sres[_gm]))
                                  if _gm.any() else float("nan"))
            de["veg_carpet_m"] = de["ckpt_med_veg"] - de["ckpt_med_hard"]
        # ground-support strata, reported as found (never censored)
        g_ = ~gt_ng
        ixg = np.clip(np.round(xyz[g_, 0] / proj.pixel_size).astype(np.int64),
                      0, ref.shape[1] - 1)
        iyg = np.clip(np.round(xyz[g_, 1] / proj.pixel_size).astype(np.int64),
                      0, ref.shape[0] - 1)
        gdist = ground_support_dist(iyg, ixg, ref.shape[0], ref.shape[1],
                                    proj.pixel_size, proj.pixel_size)
        for b in support_strata(e_full, gdist[:H, :W][valid]):
            tag = (b["stratum"].replace("<=", "le").replace(">", "gt")
                   .replace("-", "_"))
            de[f"supp_{tag}_rmse"] = b["rmse"]
            de[f"supp_{tag}_share"] = b["share"]
        s = scene_of.get(tid, "?"); sn = s
        for k in ("OA", "IoU1", "IoU2"):
            agg[sn][k].append(cm[k])
        agg[sn]["rmse"].append(de["rmse"]); agg[sn]["p95"].append(de.get("p95", np.nan))
        agg[sn]["ckpt_rmse"].append(de.get("ckpt_rmse", np.nan))
        agg[sn]["ckpt_med"].append(de.get("ckpt_med", np.nan))
        agg[sn]["ckpt_tail2"].append(de.get("ckpt_tail2", np.nan))
        agg[sn]["veg_carpet"].append(de.get("veg_carpet_m", np.nan))
        agg[sn]["ckpt_med_hard"].append(de.get("ckpt_med_hard", np.nan))
        agg[sn]["ckpt_med_veg"].append(de.get("ckpt_med_veg", np.nan))
        agg[sn]["nmad"].append(de.get("nmad", np.nan))
        per_tile.append({"tile": tid, "scene": sn, **cm, **de})
        if sn not in seen_fig:               # one figure per scene category
            dtm_error_figure(res["dem"][:H, :W], ref[:H, :W],
                             pixel_size=proj.pixel_size,
                             out_path=str(fig_dir / f"{sn.split()[0]}_dtm_error.png"),
                             title=f"{sn}  -  DTM error by height", gamma=0.7,
                             valid=valid)
            seen_fig.add(sn)

    summary = {sn: {k: float(np.nanmean(v)) for k, v in d.items()}
               for sn, d in agg.items()}
    (Path(P["out_dir"]) / "metrics_val.json").write_text(json.dumps(
        {"by_scene": summary, "per_tile": per_tile}, indent=2))
    with open(Path(P["out_dir"]) / "metrics_val.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "OA", "IoU1", "IoU2", "rmse",
                                        "p95", "ckpt_rmse", "nmad"])
        for sn, m in sorted(summary.items()):
            w.writerow([sn, f"{m['OA']:.2f}", f"{m['IoU1']:.2f}",
                        f"{m['IoU2']:.2f}", f"{m['rmse']:.3f}",
                        f"{m.get('p95', float('nan')):.3f}",
                        f"{m.get('ckpt_rmse', float('nan')):.3f}",
                        f"{m.get('nmad', float('nan')):.3f}"])
    category_rmse_bar({sn: m for sn, m in sorted(summary.items())},
                      out_path=str(fig_dir / "val_rmse_by_scene.png"))
    print("\nPer-scene validation metrics:")
    print(f"{'scene':32s} {'OA':>6} {'IoU1':>6} {'IoU2':>6} {'RMSE':>6} {'p95':>6}")
    for sn, m in sorted(summary.items()):
        print(f"{sn:32s} {m['OA']:6.2f} {m['IoU1']:6.2f} {m['IoU2']:6.2f} "
              f"{m['rmse']:6.3f} {m.get('p95', float('nan')):6.3f}  "
              f"ckpt={m.get('ckpt_rmse', float('nan')):6.3f}  "
              f"NMAD={m.get('nmad', float('nan')):6.3f}")
    # ---- low-vegetation carpet probe (signed, ground-truth only) ----
    # Per-tile gap (DEM-z median over multi-return ground points MINUS over
    # single-return ground points), averaged across tiles. Pairing within a
    # tile cancels per-tile DEM offset and isolates vegetation-linked bias.
    # Reading: |gap| <= 0.05 no carpet; 0.10-0.25 real but typical of national
    # products; > 0.25 the surface rides low veg -> a quantile/asymmetric loss
    # (documented deviation) is the lever, since L1/Charbonnier => median of
    # the (same-policy) labels and cannot see this.
    print("\nLow-vegetation carpet probe  (DEM - z at ground points, "
          "+ = DEM above measured ground):")
    print(f"{'scene':32s} {'hard(1ret)':>11} {'veg(>=2ret)':>12} "
          f"{'carpet gap':>11}")
    for sn, m in sorted(summary.items()):
        print(f"{sn:32s} {m.get('ckpt_med_hard', float('nan')):+11.3f} "
              f"{m.get('ckpt_med_veg', float('nan')):+12.3f} "
              f"{m.get('veg_carpet', float('nan')):+11.3f}")
    _allc = [m.get('veg_carpet', float('nan')) for m in summary.values()]
    _allc = [c for c in _allc if c == c]
    if _allc:
        _mc = float(np.mean(_allc))
        _verdict = ("no carpet" if abs(_mc) <= 0.05 else
                    "mild, national-product-typical" if abs(_mc) <= 0.25 else
                    "SUBSTANTIAL -- consider an asymmetric/quantile loss")
        print(f"  -> mean carpet gap across scenes = {_mc:+.3f} m ({_verdict}). "
              f"This is measured against ground truth and is invisible to "
              f"ckpt RMSE, which trusts the same labels.")
    # ---- Theta sweep (replicates paper Table VII) ----
    import numpy as _np
    grid = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 .. 0.9 (paper range)
    sweep_rows = {}
    print("\nThreshold sweep (OA% by theta; replicates paper Table VII):")
    header = "scene".ljust(14) + "".join(f"{t:>7}" for t in grid) + "   best_theta"
    print(header)
    for sn in sorted(sweep_resid):
        r = _np.concatenate(sweep_resid[sn]); g = _np.concatenate(sweep_gtng[sn])
        oas = []
        for t in grid:
            pred_ng = r >= t                      # ground if resid < t
            cm = classification_metrics(pred_ng, g)
            oas.append(cm["OA"])
        best_i = int(_np.argmax(oas)); best_t = grid[best_i]
        sweep_rows[sn] = {"grid": grid, "OA": oas, "best_theta": best_t,
                          "best_OA": oas[best_i]}
        # detailed best-theta metrics (OA/IoU/RMSE-independent classification)
        bm = classification_metrics(r >= best_t, g)
        sweep_rows[sn]["best_IoU1"] = bm["IoU1"]; sweep_rows[sn]["best_IoU2"] = bm["IoU2"]
        line = sn.ljust(14) + "".join(f"{o:7.2f}" for o in oas) + f"   {best_t:>5}"
        print(line)
        # learned-theta comparison if available
        if sweep_thpp.get(sn):
            thpp = _np.concatenate(sweep_thpp[sn])
            pred_ng_learned = r >= thpp           # per-point learned threshold
            lm = classification_metrics(pred_ng_learned, g)
            _lo = float(cfg["model"]["theta_min"])
            _tmx = cfg["model"]["theta_max"]
            _hi = float(_tmx) if _tmx is not None else float(_np.max(thpp))
            _tol = 0.01 * (_hi - _lo)
            p5, p50, p95 = (float(x) for x in _np.percentile(thpp, [5, 50, 95]))
            flo = 100.0 * float(_np.mean(thpp <= _lo + _tol))
            fhi = 100.0 * float(_np.mean(thpp >= _hi - _tol))
            sweep_rows[sn]["learned_OA"] = lm["OA"]
            sweep_rows[sn]["learned_mIoU"] = lm["mIoU"]
            sweep_rows[sn]["learned_theta_mean"] = float(thpp.mean())
            sweep_rows[sn]["learned_theta_p5_p50_p95"] = [p5, p50, p95]
            sweep_rows[sn]["learned_theta_at_bounds_pct"] = [flo, fhi]
            print(f"  -> learned theta p5/p50/p95={p5:.2f}/{p50:.2f}/{p95:.2f}m "
                  f"(@bounds {flo:.0f}%lo/{fhi:.0f}%hi): OA={lm['OA']:.2f} "
                  f"mIoU={lm['mIoU']:.2f}  (best fixed theta OA={oas[best_i]:.2f})")
    # global theta-field health: is it saturating at the [lo,hi] bounds?
    _all = [_np.concatenate(v) for v in sweep_thpp.values() if v]
    if _all:
        allth = _np.concatenate(_all)
        _lo = float(cfg["model"]["theta_min"])
        _tmx = cfg["model"]["theta_max"]
        _hi = float(_tmx) if _tmx is not None else float(_np.max(allth))
        _tol = 0.01 * (_hi - _lo)
        flo = 100.0 * float(_np.mean(allth <= _lo + _tol))
        fhi = 100.0 * float(_np.mean(allth >= _hi - _tol))
        gp5, gp50, gp95 = (float(x) for x in _np.percentile(allth, [5, 50, 95]))
        print(f"\nLearned theta field over all val points: "
              f"p5/p50/p95={gp5:.2f}/{gp50:.2f}/{gp95:.2f}m, "
              f"range=[{_lo},{_hi}]m, pinned {flo:.1f}% at lo / {fhi:.1f}% at hi")
        if fhi > 10.0:
            print(f"  [!] {fhi:.1f}% of points sit at theta_max={_hi}m -- the upper "
                  f"bound is likely clipping; raise model.theta_max and re-fit.")
        if flo > 10.0:
            print(f"  [!] {flo:.1f}% of points sit at theta_min={_lo}m -- consider "
                  f"lowering model.theta_min.")
    _allpt = [_np.concatenate(v) for v in sweep_thpt.values() if v]
    if _allpt:
        ap = _np.concatenate(_allpt)
        q5, q50, q95, q995 = (float(x) for x in
                              _np.percentile(ap, [5, 50, 95, 99.5]))
        print(f"Per-POINT theta over all val points (the operative "
              f"threshold): p5/p50/p95={q5:.2f}/{q50:.2f}/{q95:.2f}m, "
              f"p99.5={q995:.2f}m  -- classification above used this; the "
              f"field numbers above are its spatial prior.")

    # macro-optimal single theta (best mean-over-scenes), like choosing one scalar
    macro = {t: _np.mean([dict(zip(sweep_rows[sn]["grid"], sweep_rows[sn]["OA"]))[t]
                          for sn in sweep_rows]) for t in grid}
    best_macro_t = max(macro, key=macro.get)
    print(f"\nBest SINGLE theta across all scenes (macro-OA): "
          f"{best_macro_t} m  (macro-OA={macro[best_macro_t]:.2f})")
    print("Per-scene optimal thetas:",
          {sn: sweep_rows[sn]["best_theta"] for sn in sorted(sweep_rows)})
    (Path(P["out_dir"]) / "theta_sweep.json").write_text(json.dumps(
        {"grid": grid, "by_scene": sweep_rows, "macro_OA_by_theta": macro,
         "best_single_theta": best_macro_t}, indent=2))
    print(f"\nWrote metrics + figures to {P['out_dir']}")


if __name__ == "__main__":
    main()
