"""Stage 2 (learnable-theta extension): fit the per-pixel threshold field on a
FROZEN, trained DEM generator.

The paper applies a per-dataset SCALAR theta as a post-hoc step on the finished
DEM, and explicitly lists a learnable, terrain-adaptive theta as future work
("integrate this parameter into the learnable framework, enabling the network to
adaptively predict the optimal threshold for varying terrain complexities").
This script implements that future work: it freezes the trained generator and
learns a spatially varying theta(x,y) on top of the FIXED DEM.

theta is trained with a TEMPERATURE-FREE margin hinge (threshold_head.
gf_hinge_loss): it pushes theta above ground residuals and below non-ground
residuals, optimising the paper's hard rule |z-DEM| < theta directly -- there is
no soft-classification temperature anywhere. Because the generator is frozen and
already accurate (residuals << theta_max), the objective is well-posed with no
warmup. We early-stop on validation macro-OA (computed with the same hard rule).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader

from e2e_dem_gf.model.e2e_model import E2EDEMGF
from e2e_dem_gf.model.threshold_head import gf_hinge_loss, tv_loss, sample_raster
from e2e_dem_gf.data.dataset import DEMTileDataset


def denorm(y, ztop):
    return (y + 1.0) * ztop.view(-1, 1, 1, 1) / 2.0


@torch.no_grad()
def _val_macro_oa(model, dl, dev):
    """Validation OA using the LEARNED theta field with the paper's HARD rule
    (|z-DEM| < theta), plus theta-distribution stats (min/mean/max and % of
    points pinned at the [lo,hi] bounds) to reveal saturation. Returns
    (oa, stats_dict)."""
    model.eval()
    lo = float(getattr(model.thresh, "lo", 0.0))
    hi = float(getattr(model.thresh, "hi", 1.0))
    tol = 0.01 * (hi - lo)                     # "at the bound" = within 1% of range
    c = t = 0
    th_sum = 0.0; th_n = 0
    th_min = float("inf"); th_max = float("-inf"); n_lo = n_hi = 0
    for b in dl:
        x = b["input"].to(dev); ztop = b["ztop"].to(dev)
        xy = b["xy_pix"].to(dev); pz = b["pz"].to(dev)
        gg = b["gt_ground"].to(dev)
        pv = b.get("pt_valid"); pv = pv.to(dev) if pv is not None else torch.ones_like(pz)
        out = model(x)
        dem_m = denorm(out["Y"].float(), ztop)
        theta = out["theta"].float()
        dem_p = sample_raster(dem_m, xy); th = sample_raster(theta, xy)
        pred_ground = (pz - dem_p).abs() < th        # hard rule (no temperature)
        m = pv > 0.5
        c += int(((pred_ground == (gg > 0.5)) & m).sum()); t += int(m.sum())
        thv = th[m]
        if thv.numel():
            th_sum += float(thv.sum()); th_n += int(thv.numel())
            th_min = min(th_min, float(thv.min())); th_max = max(th_max, float(thv.max()))
            n_lo += int((thv <= lo + tol).sum()); n_hi += int((thv >= hi - tol).sum())
    oa = 100.0 * c / max(t, 1)
    stats = {"min": th_min if th_n else float("nan"),
             "mean": th_sum / max(th_n, 1),
             "max": th_max if th_n else float("nan"),
             "frac_lo": 100.0 * n_lo / max(th_n, 1),
             "frac_hi": 100.0 * n_hi / max(th_n, 1), "lo": lo, "hi": hi}
    return oa, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/defra.yaml")
    ap.add_argument("--ckpt", default=None, help="trained generator ckpt "
                    "(default: <out_dir>/best.pt, else last.pt)")
    ap.add_argument("--max_epochs", type=int, default=None,
                    help="cap on theta-fit epochs (default from config or 30)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    P, tr = cfg["paths"], cfg["train"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if not cfg["model"].get("learn_threshold", True):
        print("[fit_threshold] learn_threshold is false in config -> nothing to "
              "fit (paper uses a scalar theta at inference). Exiting.")
        return

    use_radio = cfg["model"].get("generator_radiometry", True)
    in_ch = 3 if use_radio else 1
    out = Path(P["out_dir"])
    ckpt = a.ckpt or (str(out / "best.pt") if (out / "best.pt").exists()
                      else str(out / "last.pt"))
    print(f"[fit_threshold] loading trained generator from {ckpt} (in_ch={in_ch})",
          flush=True)
    model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"], learn_threshold=True,
                     theta_min=cfg["model"]["theta_min"],
                     theta_max=cfg["model"]["theta_max"], in_ch=in_ch).to(dev)
    if getattr(model.thresh, "hi", 0.9) is None:
        # unbounded head: stats below compare against a finite bound; inf
        # keeps the softplus forward (see ThresholdHead) and disables the
        # pinned-at-max accounting.
        model.thresh.hi = float("inf")
    if getattr(model, "point_theta", False):
        print("[fit] NOTE: point-theta is enabled; stage-2 refits the "
              "FIELD only -- the per-point head trains jointly in 06 and "
              "is left untouched here.")
    sd = torch.load(ckpt, map_location=dev, weights_only=False)["model"]
    model.load_state_dict(sd, strict=False)        # theta head stays at init

    # FREEZE everything except the threshold head
    for p_ in model.parameters():
        p_.requires_grad_(False)
    for p_ in model.thresh.parameters():
        p_.requires_grad_(True)

    split = json.loads(Path(P["split_json"]).read_text())
    px = cfg["projection"]["pixel_size"]
    ds_tr = DEMTileDataset(P["prep_root"], split["train"], pixel_size=px,
                           out_size=tr["out_size"], crop_min_m=tr["crop_min_m"],
                           crop_max_m=tr["crop_max_m"], n_points=tr["n_points"],
                           augment=True, radiometry=use_radio,
                           cover_dilate_m=cfg.get("infer", {}).get("cover_dilate_m", 5.0))
    dl_tr = DataLoader(ds_tr, batch_size=tr["batch_size"], shuffle=True,
                       num_workers=tr["num_workers"], pin_memory=True, drop_last=True)
    dl_val = None
    if split.get("val"):
        ds_val = DEMTileDataset(P["prep_root"], split["val"], pixel_size=px,
                                out_size=tr["out_size"], n_points=tr["n_points"],
                                augment=False, radiometry=use_radio,
                                cover_dilate_m=cfg.get("infer", {}).get("cover_dilate_m", 5.0))
        dl_val = DataLoader(ds_val, batch_size=tr["batch_size"], shuffle=False,
                            num_workers=min(tr["num_workers"], 8), pin_memory=True)

    optT = torch.optim.Adam(model.thresh.parameters(), lr=tr["lr"],
                            betas=tuple(tr["betas"]))
    w_tv = tr["w_tv"]; margin = tr.get("gf_margin", 0.0)
    max_ep = a.max_epochs or tr.get("theta_fit_epochs", 30)
    patience = tr.get("theta_fit_patience", 5)
    autocast = lambda: torch.autocast(device_type=dev.split(":")[0],
                                      dtype=torch.bfloat16,
                                      enabled=tr.get("amp_bf16", True))
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None

    best_oa, bad = -1.0, 0
    for ep in range(max_ep):
        model.thresh.train()
        t0 = time.time(); run = 0.0; nb = 0
        it = (tqdm(dl_tr, desc=f"theta-fit {ep+1}/{max_ep}", leave=False)
              if tqdm else dl_tr)
        for b in it:
            x = b["input"].to(dev); ztop = b["ztop"].to(dev)
            xy = b["xy_pix"].to(dev); pz = b["pz"].to(dev)
            gg = b["gt_ground"].to(dev)
            pv = b.get("pt_valid"); pv = pv.to(dev) if pv is not None else None
            with torch.no_grad(), autocast():
                feats = model.gen(x)                          # FROZEN DEM
            dem_m = denorm(feats["Y"].float(), ztop)
            _xe = model.theta_extra(x)
            theta = model.thresh(feats["feat"].float(),
                                 extra=(_xe.float() if _xe is not None
                                        else None))    # trains
            gf = gf_hinge_loss(dem_m, theta, xy, pz, gg, margin=margin, weight=pv)
            lossT = gf + w_tv * tv_loss(theta)
            optT.zero_grad(set_to_none=True); lossT.backward(); optT.step()
            run += float(gf.detach()); nb += 1
        msg = f"[theta-fit {ep+1}/{max_ep}] hinge={run/max(nb,1):.4f} ({time.time()-t0:.0f}s)"
        if dl_val is not None:
            oa, ts = _val_macro_oa(model, dl_val, dev)
            msg += (f"  val_OA(learned-theta)={oa:.2f}"
                    f"  theta[min/mean/max]={ts['min']:.2f}/{ts['mean']:.2f}/"
                    f"{ts['max']:.2f}m  @bounds={ts['frac_lo']:.0f}%lo/"
                    f"{ts['frac_hi']:.0f}%hi")
            if ts["hi"] != float("inf") and ts["frac_hi"] > 20.0:
                msg += f"  [!] {ts['frac_hi']:.0f}% pinned at theta_max={ts['hi']}m -> widen it"
            elif ts["hi"] != float("inf") and ts["frac_lo"] > 20.0:
                msg += f"  [!] {ts['frac_lo']:.0f}% pinned at theta_min={ts['lo']}m -> lower it"
            if oa > best_oa:
                best_oa = oa; bad = 0
                torch.save({"model": model.state_dict(), "epoch": ep + 1,
                            "cfg": cfg, "stage": "theta", "val_oa": oa},
                           out / "best_theta.pt")
                msg += "  -> best_theta.pt"
            else:
                bad += 1
        print(msg, flush=True)
        if dl_val is not None and bad >= patience:
            print(f"[fit_threshold] early stop: no val improvement for "
                  f"{patience} epochs (best OA={best_oa:.2f}).", flush=True)
            break
    torch.save({"model": model.state_dict(), "cfg": cfg, "stage": "theta"},
               out / "last_theta.pt")
    print(f"[fit_threshold] done. best val OA={best_oa:.2f}. "
          f"Use best_theta.pt for inference/evaluation.", flush=True)


if __name__ == "__main__":
    main()
