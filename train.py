"""Train the end-to-end DEM-generation GAN (+ learnable threshold field).

Faithful to Xu et al. (Charbonnier multiscale recon + hinge adversarial +
adaptive adversarial weight, Adam 1e-4 cosine->1e-5, 300 epochs, 256x256
depth/DEM) and adds the soft per-pixel-threshold GF loss.

Optimisations (all toggle in configs/defra.yaml):
  torch.compile, bf16 autocast (no GradScaler needed), channels_last, TF32,
  many DataLoader workers + pin_memory + persistent_workers + prefetch,
  cached depth maps (projection runs once in preprocess, not per epoch).

Run:  python train.py --config configs/defra.yaml
"""
from __future__ import annotations
import argparse
import gc
import os, json, time, warnings
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from e2e_dem_gf.data.dataset import pp_collate as _pp_collate
from functools import partial as _partial
DataLoader = _partial(DataLoader, collate_fn=_pp_collate)


def _sacrificial_worker(_wid):
    """Mark dataloader workers as PREFERRED OOM victims. On shared hosts the
    GLOBAL kernel OOM killer can fire regardless of our cgroup headroom (a
    worker was killed 30 s into a run with our cgroup at 2.9/120 G); raising a
    worker's own oom_score_adj never needs privileges, and a dead worker is
    recoverable (see _ResilientLoader) where a dead main process is not."""
    try:
        with open("/proc/self/oom_score_adj", "w") as fh:
            fh.write("500")
    except Exception:
        pass


class _ResilientLoader:
    """Iterable wrapper that makes DataLoader worker SIGKILLs a logged
    non-event instead of a run-ending crash, with AIMD worker management
    (congestion-control style):

      * a kill rebuilds the loader and resumes the SAME pass at the same
        batch count (replacement sampling keeps the remainder i.i.d.);
      * num_workers HALVES only on a death CLUSTER (>= DEGRADE_DEATHS kills
        within DEGRADE_WINDOW delivered batches) -- isolated environmental
        kills, e.g. a noisy neighbour burst once an hour, never degrade;
      * after RECOVER_AFTER consecutively clean batches at reduced workers,
        num_workers DOUBLES back toward the configured count. (The original
        lifetime-count policy ratcheted 16 -> 4-2 over hours of sporadic
        host kills and throughput collapsed 17 -> 4 batch/s; rate, not
        count, is the signal.)

    State persists across epochs and is shown on every epoch summary line."""

    DEGRADE_DEATHS = 3
    DEGRADE_WINDOW = 3000     # delivered batches
    RECOVER_AFTER = 5000      # clean batches before stepping workers back up

    def __init__(self, factory, num_workers, tag=""):
        from collections import deque
        self._factory = factory
        self.nw0 = int(num_workers)
        self.nw = int(num_workers)
        self.deaths = 0
        self.tag = tag
        self._total = 0           # batches delivered, lifetime
        self._clean = 0           # batches since the last death
        self._death_hist = deque(maxlen=32)
        self._dl = factory(self.nw)

    def __len__(self):
        return len(self._dl)

    def _record_death(self, done, target):
        self.deaths += 1
        self._clean = 0
        self._death_hist.append(self._total)
        print(f"[loader:{self.tag}] worker killed (death #{self.deaths}) at "
              f"batch {done}/{target} -- rebuilding and continuing  "
              f"[{_mem_status()}]", flush=True)
        recent = [d for d in self._death_hist
                  if self._total - d <= self.DEGRADE_WINDOW]
        if len(recent) >= self.DEGRADE_DEATHS and self.nw > 0:
            self.nw = max(0, self.nw // 2)
            self._death_hist.clear()
            print(f"[loader:{self.tag}] {len(recent)} kills within "
                  f"{self.DEGRADE_WINDOW} batches -- degrading to "
                  f"num_workers={self.nw}/{self.nw0}"
                  + (" (in-process: no workers to kill)"
                     if self.nw == 0 else ""), flush=True)

    def _maybe_recover(self):
        if self.nw >= self.nw0 or self._clean < self.RECOVER_AFTER:
            return False
        self.nw = min(self.nw0, max(1, self.nw * 2))
        self._clean = 0
        print(f"[loader:{self.tag}] {self.RECOVER_AFTER} clean batches -- "
              f"restoring num_workers={self.nw}/{self.nw0}", flush=True)
        return True

    def __iter__(self):
        target = len(self._dl)
        done = 0
        it = iter(self._dl)
        while done < target:
            try:
                b = next(it)
            except StopIteration:
                return
            except RuntimeError as e:
                if "exited unexpectedly" not in str(e):
                    raise
                self._record_death(done, target)
                try:
                    del it
                except Exception:
                    pass
                gc.collect()
                self._dl = self._factory(self.nw)
                it = iter(self._dl)
                continue
            done += 1
            self._total += 1
            self._clean += 1
            yield b
            if self._maybe_recover():
                try:
                    del it
                except Exception:
                    pass
                gc.collect()
                self._dl = self._factory(self.nw)
                it = iter(self._dl)


def _mem_status():
    """Container-aware memory snapshot with the diagnostic that matters:
    ANON (process heap -- a Python-side leak grows this) vs FILE (page cache
    from streaming tiles -- kernel/cgroup reclaim pressure grows this).
    cgroup-v2 if present, else /proc/meminfo. Never raises."""
    try:
        gb = 1024.0 ** 3
        cur = Path("/sys/fs/cgroup/memory.current")
        if cur.exists():
            c = int(cur.read_text()) / gb
            m = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            mtxt = "inf" if m == "max" else f"{int(m)/gb:.0f}G"
            anon = filec = None
            try:
                stat = dict(ln.split() for ln in
                            Path("/sys/fs/cgroup/memory.stat")
                            .read_text().splitlines())
                anon = int(stat.get("anon", 0)) / gb
                filec = int(stat.get("file", 0)) / gb
            except Exception:
                pass
            extra = (f" anon {anon:.1f}G file {filec:.1f}G"
                     if anon is not None else "")
            # /proc/meminfo shows the HOST on shared boxes (no lxcfs):
            # neighbour-tenant pressure that can OOM-kill us from outside
            # our cgroup becomes visible here.
            try:
                for ln in Path("/proc/meminfo").read_text().splitlines():
                    if ln.startswith("MemAvailable"):
                        ha = int(ln.split()[1]) / (1024.0 ** 2)
                        extra += f" host-avail {ha:.0f}G"
                        break
            except Exception:
                pass
            return f"mem {c:.1f}G/{mtxt}{extra}"
        info = {}
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            info[k] = int(v.strip().split()[0]) / (1024.0 ** 2)
        return (f"mem avail {info.get('MemAvailable', 0):.1f}G"
                f"/{info.get('MemTotal', 0):.1f}G")
    except Exception:
        return "mem ?"


def _loader_ctx(tr):
    """Multiprocessing context for DataLoader workers. Python 3.14 changed the
    Linux default start method from 'fork' to 'forkserver'; forkserver workers
    are FRESH interpreters that re-import torch (large private RSS each), so
    many persistent workers can OOM the host -- the classic symptom is
    "DataLoader worker exited unexpectedly" with no worker traceback (SIGKILL
    by the kernel OOM killer). 'fork' shares pages copy-on-write, as Linux
    DataLoaders have done for years. Override via train.loader_mp_context."""
    if tr.get("num_workers", 0) <= 0:
        return None
    name = str(tr.get("loader_mp_context", "fork")).lower()
    if name in ("default", "none", ""):
        return None
    try:
        import torch.multiprocessing as _tmp
        return _tmp.get_context(name)
    except Exception as _e:
        print(f"[train] loader_mp_context={name!r} unavailable "
              f"({type(_e).__name__}); using interpreter default", flush=True)
        return None

from e2e_dem_gf.model.e2e_model import E2EDEMGF
from e2e_dem_gf.model.threshold_head import gf_hinge_loss, tv_loss, gf_hinge_from_resid, point_theta_inputs
from e2e_dem_gf.model import losses as L
from e2e_dem_gf.model.projection import denormalise as _denorm_t  # noqa
from e2e_dem_gf.data.dataset import DEMTileDataset
from e2e_dem_gf.utils.metrics import classification_metrics, dem_rmse
from e2e_dem_gf.model.threshold_head import sample_raster


def _finite(name, t, ep, bi, extra=""):
    """First non-finite tensor -> print a precise report and signal abort."""
    import torch as _t
    if not _t.is_tensor(t):
        return True
    bad = (~_t.isfinite(t)).sum().item()
    if bad:
        with _t.no_grad():
            print(f"\n[NaN] ep{ep+1} step{bi}: '{name}' has {bad}/{t.numel()} "
                  f"non-finite values. {extra}", flush=True)
        return False
    return True


def denorm(y, ztop):                       # (B,1,H,W),(B,) -> metres
    return (y + 1.0) * ztop.view(-1, 1, 1, 1) / 2.0


@torch.no_grad()
def _pp_from(batch, dev):
    """Pillar-encoder inputs from a batch (None when absent)."""
    if "pp_xy" not in batch:
        return None
    return (batch["pp_xy"].to(dev, non_blocking=True).float(),
            batch["pp_attr"].to(dev, non_blocking=True).float(),
            batch["pp_bidx"].to(dev, non_blocking=True))


def _p2p_from(batch, dev):
    """Paired displacement targets for the MeanFlow head."""
    if "pp_dz" not in batch:
        return None
    return (batch["pp_dz"].to(dev, non_blocking=True).float(),
            batch["pp_dzm"].to(dev, non_blocking=True).float())


def validate(model, dl_val, dev, autocast, denorm, theta_scalar,
             scene_of=None, scene_names=None, img_dir=None, epoch=None,
             pixel_size=0.5, images_per_scene=2,
             theta_range=(0.1, 0.9)):
    """Run GF on the held-out val tiles; return OA / IoU / RMSE dict.

    If ``img_dir`` is given, writes up to ``images_per_scene`` panels PER
    SCENE (so every terrain class is covered, not just the first tiles in
    loader order) into ``img_dir`` -- the same visual evaluate.py produces for
    a finished model, so training progress can be eyeballed every N epochs."""
    model.eval()
    _img_saved = 0
    _img_scene = {}
    # standards-suite aggregates (see utils/metrics.py): pooled signed-error
    # subsample (robust stats / strata) + pooled checkpoint residuals
    _g_e, _g_d = [], []
    _ck = {}            # scene -> [sum_sq, n]
    _ck_res = {}        # scene -> [signed residual subsamples] for ROBUST
                        # checkpoint stats: med/NMAD/tail are immune to the
                        # mislabeled-structure tails (roof/deck returns
                        # classified as ground in the EA data) that inflate
                        # ckpt RMSE while the model is actually CORRECT.
    tiles_detail = []
    if img_dir is not None:
        try:
            from pathlib import Path as _Path
            _Path(img_dir).mkdir(parents=True, exist_ok=True)
        except Exception:
            img_dir = None
    from collections import defaultdict
    acc = defaultdict(lambda: {"TP1": 0, "FP1": 0, "TP2": 0, "FP2": 0,
                               "se": 0.0, "npix": 0})
    def add(key, tp1, fp1, tp2, fp2, se_, np_):
        a = acc[key]; a["TP1"] += tp1; a["FP1"] += fp1; a["TP2"] += tp2
        a["FP2"] += fp2; a["se"] += se_; a["npix"] += np_
    tile_rmse = []      # (rmse_m, ztop, scene_name) per val tile -> median/robust stats
    _th_pool = []       # learned-theta values at valid points (joint mode)
    _clb_corr = 0; _clb_tot = 0  # GF-classifier: paper-rule(0.5) base
    _tch_c = 0; _tch_t = 0; _tun_c = 0; _tun_t = 0  # temporal split
    _abl_on = 0; _abl_off = 0; _abl_t = 0  # prior-ablation counterfactual
    _p2p_err = []               # P2P MeanFlow: (terrain@pt - GT@pt)
    _p2p_mag = []               # P2P: |dz_hat| (prior-collapse alarm)
    _op_corr = 0; _op_tot = 0   # operative point-rule counters (same
                                # mask; pooled by ablation_report.py)
    _nc_corr = 0; _nc_tot = 0   # ablation: point rule WITHOUT column ctx
    _cf_corr = 0; _cf_tot = 0   # counterfactual FIELD-rule OA when the
                                # operative rule is per-point: same DEM,
                                # same points, two rules -> the point
                                # head's measured contribution per val.
    _clf_corr = 0; _clf_tot = 0  # counterfactual: the gfc CLASSIFIER's
                                # OA on the SAME points, reported beside
                                # the operative theta rule so the two
                                # heads compete head-to-head each epoch.
    try:
        from tqdm import tqdm
        val_iter = tqdm(dl_val, desc="  validating", unit="batch",
                        dynamic_ncols=True, leave=False)
    except Exception:
        val_iter = dl_val
    for batch in val_iter:
        tids = batch.get("tile_id")
        if tids is not None and not isinstance(tids, (list, tuple)):
            try:
                tids = list(tids)
            except Exception:
                tids = None
        x = batch["input"].to(dev, non_blocking=True)
        depth = batch["depth"].to(dev, non_blocking=True)  # depth channel (viz only)
        ztop = batch["ztop"].to(dev, non_blocking=True)
        gt = batch["gt"].to(dev, non_blocking=True)
        gt = torch.nan_to_num(gt)   # voids are masked below, but 0*NaN=NaN would poison the per-scene RMSE
        xy = batch["xy_pix"].to(dev, non_blocking=True)
        pz = batch["pz"].to(dev, non_blocking=True)
        gg = batch["gt_ground"].to(dev, non_blocking=True)     # 1=ground
        pv = batch.get("pt_valid")
        pv = pv.to(dev) if pv is not None else torch.ones_like(pz)
        out = model(x, pp=_pp_from(batch, dev))                 # fp32 (eval; no autocast)
        dem_m = denorm(out["Y"].float(), ztop)                  # (B,1,H,W) m
        # per-pixel theta field (metres, bounded [theta_min,theta_max]) -- the
        # head is fit in stage 2; during stage 1 it sits at its init and the
        # HARD rule below still uses the paper's scalar. Resized exactly as
        # gf/infer does so panels show what inference would use.
        th_map = out.get("theta")
        if th_map is not None and th_map.shape[-2:] != dem_m.shape[-2:]:
            import torch.nn.functional as _F
            th_map = _F.interpolate(th_map.float(), size=dem_m.shape[-2:],
                                    mode="bilinear", align_corners=False)
        # DEM RMSE vs GT raster (both denormalised to metres);
        # accumulated per-scene below via add()/per_se -- no global se/npix.
        gt_m = denorm(gt.float(), ztop)
        depth_m = denorm(depth.float(), ztop) if img_dir is not None else None
        # point classification: ground iff |pz - DEM| < theta (the paper's
        # hard rule). With joint theta the caller passes theta_scalar=None
        # and the LEARNED field is sampled at the points, so OA/mIoU track
        # the real threshold from epoch 1; otherwise the paper's scalar.
        dem_p = sample_raster(dem_m, xy)                        # (B,N)
        gtp_pt = None
        if getattr(model, "mf", None) is not None:
            # P2P MeanFlow (CHANGES #52): terrain at a point = z minus the
            # ONE-STEP sampled displacement (eq. 14 of the MeanFlow paper;
            # fixed seed => epoch-comparable). This dem_p then feeds the
            # ENTIRE point metric suite -- ckpt RMSE/med/NMAD, the GF rule,
            # per-scene table and curves -- making them all point-based.
            ztt_b = batch["ztop"].to(dev, non_blocking=True).float()
            _zn_pt = 2.0 * pz / ztt_b[:, None].clamp(min=1e-3) - 1.0
            _at_pt = torch.stack(
                [_zn_pt,
                 batch["pt_inten"].to(dev, non_blocking=True).float(),
                 batch["pt_nret"].to(dev, non_blocking=True).float()], -1)
            _Bv, _Nv = pz.shape
            _bi_pt = torch.arange(_Bv, device=dev).repeat_interleave(_Nv)
            # posterior-mean estimate: average K one-step draws so the
            # metrics measure the estimate, not single-draw sampling noise
            _dzh = sum(model.mf.sample_dz(out["feat"].float(),
                                          xy.reshape(-1, 2).float(),
                                          _at_pt.reshape(-1, 3), _bi_pt,
                                          ztt_b, steps=1, seed=_s)
                       for _s in range(4)) / 4.0
            dem_p = pz - _dzh.view(_Bv, _Nv)
            gtp_pt = sample_raster(gt_m, xy)
            _fin = (pv > 0.5) & torch.isfinite(gtp_pt)
            _p2p_err.append((dem_p - gtp_pt)[_fin].detach().float().cpu())
            _p2p_mag.append(_dzh.detach().abs().float().cpu())
        pt_th = None
        pt_th_nc = None     # bound even in scalar mode: the panel call
        _th_fld = None      # probes these names (UnboundLocal otherwise)
        if theta_scalar is None and th_map is not None:
            th = sample_raster(th_map, xy)
            pt_th_nc = None             # point rule w/o column-attention
            _th_fld = th                # field rule, kept for the
                                        # counterfactual OA
            if getattr(model, "point_theta", False):
                _vv, _arv = point_theta_inputs(
                    dem_m, th_map.float(), x.float(), xy, pz,
                    batch["pt_inten"].to(dev, non_blocking=True).float(),
                    batch["pt_nret"].to(dev, non_blocking=True).float())
                _nbv = batch.get("nbr_feat"); _nmv = batch.get("nbr_mask")
                if _nbv is not None:
                    _nbv = _nbv.to(dev, non_blocking=True).float()
                    _nmv = _nmv.to(dev, non_blocking=True).float()
                pt_th = model.point_head(_vv, nbr=_nbv, nbr_mask=_nmv)
                if (getattr(model, "point_context", False)
                        and _nbv is not None):
                    # in-run before/after: same head, context branch OFF
                    pt_th_nc = model.point_head(_vv, use_context=False)
                th = pt_th          # the OPERATIVE threshold per point
            _th_pool.append(th[pv > 0.5].detach().float().cpu())
        else:
            th = torch.full_like(
                dem_p, float(theta_scalar if theta_scalar is not None else 0.5))
            if getattr(model, "gfc", None) is not None:
                # CHANGES #55: learned decision replaces the residual
                # rule. Encoded as +-inf per-point thresholds so ALL
                # downstream machinery (confusion, per-scene, counters,
                # panels) is consumed unchanged. Also accumulates the
                # paper-rule(0.5 m) counterfactual OA.
                _zn_pt = (2.0 * pz
                          / batch["ztop"].to(dev).float()[:, None]
                          .clamp(min=1e-3) - 1.0)
                _exv = None
                if model.gf_temporal and "pp_prevdtm" in batch:
                    _pvdv = batch["pp_prevdtm"].to(dev).float()
                    _pvov = batch["pp_prevok"].to(dev).float()
                    _exv = torch.stack(
                        [(pz - _pvdv) * _pvov / 10.0,
                         (_pvdv - dem_p) * _pvov / 10.0, _pvov], -1)
                _lgv = model.gf_logits(out["feat"].float(), xy.float(),
                                       pz - dem_p, _zn_pt,
                                       batch["pt_inten"].to(dev).float(),
                                       batch["pt_nret"].to(dev).float(),
                                       extra=_exv)
                th = torch.where(torch.sigmoid(_lgv) > 0.5,
                                 torch.full_like(th, 1e9),
                                 torch.full_like(th, -1.0))
                if (getattr(model, "gf_temporal", False)
                        and "pp_prevdtm" in batch):
                    # temporal falsifier: OA split by change vs the
                    # prior epoch terrain (|z - prev_DTM| > 1 m) among
                    # prior-covered points -- anti-shortcut evidence.
                    _pvo2 = batch["pp_prevok"].to(dev).float() > 0.5
                    _chg2 = _pvo2 & ((pz - batch["pp_prevdtm"]
                                      .to(dev).float()).abs() > 1.0)
                    _ok2 = ((~(torch.sigmoid(_lgv) > 0.5))
                            == (gg < 0.5))
                    _m2c = (pv > 0.5) & _chg2
                    _m2u = (pv > 0.5) & _pvo2 & ~_chg2
                    _tch_c += int(_ok2[_m2c].sum())
                    _tch_t += int(_m2c.sum())
                    _tun_c += int(_ok2[_m2u].sum())
                    _tun_t += int(_m2u.sum())
                    # prior-ablation counterfactual: same model, same
                    # points, temporal features zeroed -- the direct
                    # per-epoch answer to "is the prior helping?"
                    with torch.no_grad():
                        _lgv0 = model.gf_logits(out["feat"].float(), xy.float(),
                                               pz - dem_p, _zn_pt,
                                               batch["pt_inten"].to(dev).float(),
                                               batch["pt_nret"].to(dev).float(),
                                               extra=None)
                    _ok0 = ((~(torch.sigmoid(_lgv0) > 0.5))
                            == (gg < 0.5))
                    _mab = (pv > 0.5) & _pvo2
                    _abl_on += int(_ok2[_mab].sum())
                    _abl_off += int(_ok0[_mab].sum())
                    _abl_t += int(_mab.sum())
                _mvb = pv > 0.5
                _clb_corr += int((((pz - dem_p).abs() >= 0.5)
                                  == (gg < 0.5))[_mvb].sum().item())
                _clb_tot += int(_mvb.sum())
        resid = (pz - dem_p).abs()
        pred_ground = (resid < th)
        m = pv > 0.5
        pred_ng = (~pred_ground) & m
        gt_ng = (gg < 0.5) & m                                  # gg=1 ground -> ng = gg<0.5
        if pt_th is not None:
            _png_f = (~(resid < _th_fld)) & m
            _cf_corr += int((_png_f == gt_ng)[m].sum())
            _png_op = (~(resid < th)) & m
            _op_corr += int((_png_op == gt_ng)[m].sum())
            _op_tot += int(m.sum())
            _cf_tot += int(m.sum())
            if pt_th_nc is not None:
                _png_nc = (~(resid < pt_th_nc)) & m
                _nc_corr += int((_png_nc == gt_ng)[m].sum())
                _nc_tot += int(m.sum())
            if getattr(model, "gfc", None) is not None:
                # CHANGES #60: the gfc CLASSIFIER decision (ground iff
                # sigmoid(logit)>0.5) scored on the SAME valid points -- a
                # counterfactual beside the operative theta rule. DEM and
                # all RMSE/ckpt metrics are identical between the two; only
                # the point decision differs, so OA is the head-to-head.
                _znc = (2.0 * pz / batch["ztop"].to(dev).float()[:, None]
                        .clamp(min=1e-3) - 1.0)
                _exc = None
                if (getattr(model, "gf_temporal", False)
                        and "pp_prevdtm" in batch):
                    _pdc = batch["pp_prevdtm"].to(dev).float()
                    _poc = batch["pp_prevok"].to(dev).float()
                    _exc = torch.stack([(pz - _pdc) * _poc / 10.0,
                                        (_pdc - dem_p) * _poc / 10.0,
                                        _poc], -1)
                _lgc = model.gf_logits(
                    out["feat"].float(), xy.float(), pz - dem_p, _znc,
                    batch["pt_inten"].to(dev).float(),
                    batch["pt_nret"].to(dev).float(), extra=_exc)
                _pngc = (~(torch.sigmoid(_lgc) > 0.5)) & m
                _clf_corr += int((_pngc == gt_ng)[m].sum())
                _clf_tot += int(m.sum())
        # per-sample so we can attribute to scene; cheap at val batch sizes
        Bn = pred_ng.shape[0]
        # RMSE over VALID (point-supported) pixels only -- exclude no-return voids
        # whose GT is TIN interpolation across a gap (not measured ground).
        gmask = batch.get("gt_mask")
        gmask = (gmask.to(dev).float() if gmask is not None
                 else torch.ones_like(dem_m))
        gtd = batch.get("gt_dist")
        gtd = gtd.to(dev, non_blocking=True).float() if gtd is not None else None
        # raster evaluation mask: interior-of-coverage when the loader emits
        # it (trims the swath-edge ribbon where GT/input are extrapolated);
        # classification and checkpoint metrics are point-based and unaffected.
        evm = batch.get("eval_mask")
        evm = evm.to(dev, non_blocking=True).float() if evm is not None else gmask
        se_map = ((dem_m - gt_m) ** 2) * evm
        per_se = se_map.flatten(1).sum(1).detach().cpu().tolist()
        per_px_b = gmask.flatten(1).sum(1).clamp(min=1.0).detach().cpu().tolist()
        ztops = ztop.detach().cpu().tolist()
        for bi2 in range(Bn):
            per_px = per_px_b[bi2]
            rmse_t = (per_se[bi2] / max(per_px, 1)) ** 0.5
            ztt = ztops[bi2] if isinstance(ztops, list) else float(ztop)
            # scene_of maps tile_id -> display NAME directly (authoritative
            # manifest column); the old two-level int->name remap is gone.
            scn = (scene_of.get(tids[bi2], "?")
                   if (scene_of and tids is not None) else "?")
            tnm = (str(tids[bi2]) if tids is not None else f"tile{bi2}")
            tile_rmse.append((rmse_t, ztt, scn, tnm))
            # ---- standards suite per tile (utils/metrics.py rationale) ----
            from e2e_dem_gf.utils.metrics import (robust_error_stats,
                                                  checkpoint_stats,
                                                  support_strata, SUPPORT_EDGES)
            vsel = evm[bi2, 0] > 0.5
            e_np = (dem_m[bi2, 0] - gt_m[bi2, 0])[vsel].detach().cpu().numpy()
            rst = robust_error_stats(e_np)
            gsel_pts = (gg[bi2] > 0.5) & (pv[bi2] > 0.5)
            cres = (dem_p[bi2] - pz[bi2])[gsel_pts].detach().cpu().numpy()
            cst = checkpoint_stats(cres)
            d_np = None; far_share = float("nan")
            if gtd is not None:
                d_np = gtd[bi2, 0][vsel].detach().cpu().numpy()
                far_share = float((d_np > SUPPORT_EDGES[-1]).mean()) if d_np.size else 0.0
            # global pools (subsampled: robust stats need values, not sums)
            if e_np.size:
                kk = min(2048, e_np.size)
                ii = np.random.choice(e_np.size, kk, replace=False)
                _g_e.append(e_np[ii])
                if d_np is not None:
                    _g_d.append(d_np[ii])
            if cst["n"] > 0:
                for key in ("__all__", scn):
                    a = _ck.setdefault(key, [0.0, 0])
                    a[0] += float(np.sum(cres ** 2)); a[1] += int(cst["n"])
                    kk = min(1024, cres.size)
                    _ck_res.setdefault(key, []).append(
                        cres[np.random.choice(cres.size, kk, replace=False)])
            tiles_detail.append({"tile_id": tnm, "scene": scn,
                "ztop_m": round(ztt, 1), "rmse_m": round(rmse_t, 4),
                "med_m": round(rst.get("med", float("nan")), 4),
                "nmad_m": round(rst.get("nmad", float("nan")), 4),
                "q95_m": round(rst.get("q95", float("nan")), 4),
                "bias_m": round(rst.get("bias", float("nan")), 4),
                "ckpt_rmse_m": round(cst["rmse"], 4), "ckpt_n": cst["n"],
                "ckpt_med_m": round(cst.get("med", float("nan")), 4),
                "ckpt_tail2_share": round(float(np.mean(np.abs(cres) > 2.0))
                                          if cst["n"] else float("nan"), 4),
                "far_gt_share": round(far_share, 4)})
            # quota PER SCENE so every terrain class gets panels, not just the
            # first tiles in loader order
            if img_dir is not None and _img_scene.get(scn, 0) < images_per_scene:
                try:
                    from e2e_dem_gf.viz.dtm_error import dem_val_panel
                    safe = "".join(c if (c.isalnum() or c in "._-") else "_"
                                   for c in tnm)[:80]
                    scsafe = "".join(c if (c.isalnum() or c in "._-") else "_"
                                     for c in scn)
                    ep_tag = f"ep{epoch:04d}_" if epoch is not None else ""
                    if getattr(model, "mf", None) is not None:
                        from e2e_dem_gf.viz.p2p_panel import p2p_val_panel
                        p2p_val_panel(
                            out_path=str(Path(img_dir)
                                         / f"{ep_tag}{scsafe}__{safe}.png"),
                            title=(f"{tnm} \u2014 {scn}"
                                   + (f" \u2014 epoch {epoch}"
                                      if epoch is not None else "")
                                   + f" \u2014 ztop {ztt:.0f} m  [P2P]"),
                            xy=xy[bi2].detach().cpu().numpy(),
                            pz=pz[bi2].detach().cpu().numpy(),
                            dem_pt=dem_p[bi2].detach().cpu().numpy(),
                            gt_pt=(gtp_pt[bi2].detach().cpu().numpy()
                                   if gtp_pt is not None else None),
                            gg=gg[bi2].detach().cpu().numpy(),
                            pv=pv[bi2].detach().cpu().numpy(),
                            tau=float(theta_scalar
                                      if theta_scalar is not None
                                      else 0.5),
                            pixel_size=pixel_size)
                        _img_scene[scn] = _img_scene.get(scn, 0) + 1
                        _img_saved += 1
                    else:
                        ttl = (f"{tnm}   \u2014   {scn}"
                               + (f"   \u2014   epoch {epoch}" if epoch is not None
                                  else "")
                               + f"   \u2014   ztop {ztt:.0f} m")
                        _th_pts = (pt_th if pt_th is not None
                                   else (th if getattr(model, "gfc",
                                         None) is not None else None))
                        dem_val_panel(
                            depth_m[bi2, 0].detach().cpu().numpy(),
                            dem_m[bi2, 0].detach().cpu().numpy(),
                            gt_m[bi2, 0].detach().cpu().numpy(),
                            pixel_size=pixel_size,
                            valid=evm[bi2, 0].detach().cpu().numpy() > 0.5,
                            out_path=str(Path(img_dir)
                                         / f"{ep_tag}{scsafe}__{safe}.png"),
                            title=ttl,
                            pt_xy=xy[bi2].detach().cpu().numpy(),
                            pt_z=pz[bi2].detach().cpu().numpy(),
                            pt_ground=gg[bi2].detach().cpu().numpy(),
                            pt_valid=pv[bi2].detach().cpu().numpy(),
                            gt_dist=(gtd[bi2, 0].detach().cpu().numpy()
                                     if gtd is not None else None),
                            ckpt=cst, ckpt_resid=cres,
                            theta=(th_map[bi2, 0].detach().cpu().numpy()
                                   if th_map is not None else None),
                            theta_used=(float(theta_scalar)
                                        if theta_scalar is not None else
                                        float(th_map[bi2].detach().median())
                                        if th_map is not None else 0.5),
                            pt_out=(((resid[bi2] >= _th_pts[bi2])
                                     & (gg[bi2] > 0.5) & (pv[bi2] > 0.5))
                                    .detach().cpu().numpy()
                                    if _th_pts is not None else None),
                            pt_in_ng=(((resid[bi2] < _th_pts[bi2])
                                       & (gg[bi2] < 0.5) & (pv[bi2] > 0.5))
                                      .detach().cpu().numpy()
                                      if _th_pts is not None else None),
                            pt_changed=(((batch["pp_prevok"][bi2].to(dev)
                                          > 0.5)
                                         & ((pz[bi2]
                                             - batch["pp_prevdtm"][bi2]
                                             .to(dev).float()).abs()
                                            > 1.0)).cpu().numpy()
                                        if ("pp_prevdtm" in batch
                                            and getattr(model,
                                                        "gf_temporal",
                                                        False))
                                        else None),
                            input_label=("input points \u2192 learned pillar "
                                         "projection (display: envelope)"
                                         if getattr(model, "pillar", None)
                                         is not None else None),
                            point_mod=bool(pt_th is not None),
                            point_ctx=bool(pt_th_nc is not None),
                            pt_flip=(((resid[bi2] < pt_th[bi2])
                                      != (resid[bi2] < pt_th_nc[bi2]))
                                     .float().cpu().numpy()
                                     if pt_th_nc is not None else None),
                            theta_range=theta_range)
                    _img_scene[scn] = _img_scene.get(scn, 0) + 1
                    _img_saved += 1
                except Exception as _e:
                    if _img_saved == 0:
                        print(f"[val] image dump skipped ({type(_e).__name__}: {_e})",
                              flush=True)
                    img_dir = None
            mm = m[bi2]
            tp1 = int((pred_ng[bi2] & gt_ng[bi2]).sum())
            fp1 = int((pred_ng[bi2] & ~gt_ng[bi2] & mm).sum())
            tp2 = int((~pred_ng[bi2] & ~gt_ng[bi2] & mm).sum())
            fp2 = int((~pred_ng[bi2] & gt_ng[bi2]).sum())
            sid = (scene_of.get(tids[bi2]) if (scene_of and tids is not None)
                   else None)
            add("__all__", tp1, fp1, tp2, fp2, per_se[bi2], per_px)
            if sid is not None:
                add(sid, tp1, fp1, tp2, fp2, per_se[bi2], per_px)

    def metrics(a):
        tot = max(a["TP1"] + a["TP2"] + a["FP1"] + a["FP2"], 1)
        i1 = a["TP1"] / max(a["TP1"] + a["FP1"] + a["FP2"], 1)
        i2 = a["TP2"] / max(a["TP2"] + a["FP2"] + a["FP1"], 1)
        return {"OA": 100.0 * (a["TP1"] + a["TP2"]) / tot, "IoU1": 100.0 * i1,
                "IoU2": 100.0 * i2, "mIoU": 50.0 * (i1 + i2),
                "RMSE": (a["se"] / max(a["npix"], 1)) ** 0.5,
                "n": a["npix"]}
    out = metrics(acc["__all__"])
    per_scene = {}
    for sid, a in acc.items():
        if sid == "__all__":
            continue
        nm = (scene_names.get(sid, str(sid)) if scene_names else str(sid))
        per_scene[nm] = metrics(a)
    out["per_scene"] = per_scene
    # robust RMSE summary (mean is dominated by rare high-relief tiles)
    if tile_rmse:
        import statistics as _st
        rs = sorted(r for r, _, _, _ in tile_rmse)
        out["rmse_mean"] = sum(rs) / len(rs)
        out["rmse_median"] = _st.median(rs)
        out["rmse_p90"] = rs[min(len(rs) - 1, int(0.9 * len(rs)))]
        # worst 3 tiles (by rmse) with their ztop -> show the ztop dependence
        worst = sorted(tile_rmse, key=lambda t: -t[0])[:3]
        out["rmse_worst"] = [(round(r, 2), round(z, 1), sc)
                             for r, z, sc, _t in worst]
        # full per-tile table -> persisted by the caller (val_tiles/*.csv)
        out["tiles"] = tiles_detail
    from e2e_dem_gf.utils.metrics import (robust_error_stats, checkpoint_stats,
                                          support_strata)
    if _g_e:
        ge = np.concatenate(_g_e)
        out["robust"] = robust_error_stats(ge)
        if _g_d:
            out["strata"] = support_strata(ge, np.concatenate(_g_d))
    if _p2p_err:
        _pe = torch.cat(_p2p_err).numpy()
        _nm = 1.4826 * float(np.median(np.abs(_pe - np.median(_pe))))
        print(f"[val ep {epoch}] P2P point metrics (ALL valid pts, "
              f"n={_pe.size}): RMSE="
              f"{float(np.sqrt((_pe ** 2).mean())):.3f}  "
              f"med={float(np.median(_pe)):+.3f}  NMAD={_nm:.3f} m  "
              f"(one-step MeanFlow; ckpt block = ground checkpoints "
              f"of the same per-point terrain)", flush=True)
    if _abl_t > 0:
        print(f"[val ep {epoch}] temporal ablation (prior-covered pts): "
              f"OA with prior = {100.0 * _abl_on / _abl_t:.2f} vs "
              f"prior-zeroed = {100.0 * _abl_off / _abl_t:.2f} "
              f"(n={_abl_t})", flush=True)
    if _tch_t + _tun_t > 0:
        print(f"[val ep {epoch}] temporal prior: OA on CHANGED pts "
              f"(|z-prevDTM|>1m) = "
              f"{100.0 * _tch_c / max(_tch_t, 1):.2f} (n={_tch_t})  |  "
              f"unchanged = {100.0 * _tun_c / max(_tun_t, 1):.2f} "
              f"(n={_tun_t})", flush=True)
    if _clb_tot > 0:
        print(f"[val ep {epoch}] GF classifier operative (OA above) vs "
              f"paper-rule(0.5 m) counterfactual OA = "
              f"{100.0 * _clb_corr / _clb_tot:.2f}", flush=True)
    out["ablate"] = {"op_corr": _op_corr, "op_tot": _op_tot,
                     "nc_corr": _nc_corr, "nc_tot": _nc_tot,
                     "cf_corr": _cf_corr, "cf_tot": _cf_tot,
                     "clf_corr": _clf_corr, "clf_tot": _clf_tot}
    if _nc_tot > 0:
        print(f"[val ep {epoch}] context ablation: point-rule OA "
              f"OPERATIVE = {out.get('OA', float('nan')):.2f}  |  "
              f"WITHOUT column-attention = "
              f"{100.0 * _nc_corr / _nc_tot:.2f}  "
              f"(gap = the context branch's measured contribution)")
    if _cf_tot > 0:
        print(f"[val ep {epoch}] counterfactual FIELD-rule OA = "
              f"{100.0 * _cf_corr / _cf_tot:.2f}  vs operative "
              f"{out.get('OA', float('nan')):.2f}  "
              f"(gap = the point head's measured contribution)",
              flush=True)
    if _clf_tot > 0:
        print(f"[val ep {epoch}] head-to-head GF rule: operative "
              f"theta-rule OA = {out.get('OA', float('nan')):.2f}  |  "
              f"gfc-classifier OA = {100.0 * _clf_corr / _clf_tot:.2f}"
              f"  (same DEM/points; pick the higher around epoch 10)",
              flush=True)
    if _th_pool:
        _tv = torch.cat(_th_pool).numpy()
        _mode = ("operative per-point"
                 if getattr(model, "point_theta", False)
                 else "field at points")
        _msg = (f"[val ep {epoch}] learned theta @points "
                f"({_mode}): "
                f"p5/p50/p95 = {np.percentile(_tv, 5):.2f}/"
                f"{np.percentile(_tv, 50):.2f}/"
                f"{np.percentile(_tv, 95):.2f} m")
        if theta_range is not None:
            _hi2 = float(theta_range[1])
            _sat = 100.0 * float((_tv >= _hi2 - 1e-3).mean())
            _msg += f"; {_sat:.1f}% at the theta_max={_hi2:g} ceiling"
            if _sat > 5.0:
                _msg += (" -- the bound binds; model.theta_max: "
                         "null removes it (softplus head)")
        else:
            _msg += (f"; p99.5 = {np.percentile(_tv, 99.5):.2f} m "
                     f"(unbounded head; level set by the hinge)")
        print(_msg, flush=True)
    if "__all__" in _ck:
        ssq, n = _ck["__all__"]
        out["ckpt"] = {"rmse": (ssq / max(n, 1)) ** 0.5, "n": n}
        ra = np.concatenate(_ck_res["__all__"])
        med = float(np.median(ra))
        out["ckpt"].update({
            "med": med,
            "nmad": float(1.4826 * np.median(np.abs(ra - med))),
            "tail2": float(np.mean(np.abs(ra) > 2.0))})
        for nm in list(out.get("per_scene", {})):
            if nm in _ck:
                s2, n2 = _ck[nm]
                out["per_scene"][nm]["ckpt_RMSE"] = (s2 / max(n2, 1)) ** 0.5
                rs = np.concatenate(_ck_res[nm])
                m2 = float(np.median(rs))
                out["per_scene"][nm]["ckpt_med"] = m2
                out["per_scene"][nm]["ckpt_NMAD"] = float(
                    1.4826 * np.median(np.abs(rs - m2)))
                out["per_scene"][nm]["ckpt_tail2"] = float(
                    np.mean(np.abs(rs) > 2.0))
    out["tile_rmse"] = tile_rmse
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tr, P = cfg["train"], cfg["paths"]
    dev = a.device

    faithful = tr.get("faithful", False)   # paper-exact: fp32, no compile, no channels_last
    if faithful:
        print("[faithful] paper-exact execution: fp32, no compile, no "
              "channels_last (RTX 4080 baseline). Speed flags overridden.",
              flush=True)
    if tr.get("tf32", True) and not faithful:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    split = json.loads(Path(P["split_json"]).read_text())
    _pc_on = (bool(cfg["model"].get("point_context", False))
              and bool(cfg["model"].get("point_theta", False)))
    _pc_r = (float(cfg["model"].get("point_context_radius_m", 10.0))
             if _pc_on else None)
    _pc_k = int(cfg["model"].get("point_context_k", 32)) if _pc_on else 0
    _plc = (cfg["model"].get("encoder", "projection") == "pillar")
    _p2p = bool(cfg["model"].get("p2p_meanflow", False))
    _mf_w = (float(cfg["train"].get("meanflow_weight", 1.0))
             if _p2p else 0.0)
    _gf_w = (float(cfg["train"].get("gf_weight", 1.0))
             if cfg["model"].get("gf_classifier", False) else 0.0)
    ds = DEMTileDataset(P["prep_root"], split["train"],
                        pixel_size=cfg["projection"]["pixel_size"],
                        out_size=tr["out_size"], crop_min_m=tr["crop_min_m"],
                        crop_max_m=tr["crop_max_m"], n_points=tr["n_points"],
                                drop_page_cache=tr.get("drop_page_cache", "auto"),
                        augment=True,
                        radiometry=cfg["model"].get("generator_radiometry", True),
                        cover_dilate_m=cfg.get("infer", {}).get("cover_dilate_m", 5.0),
                        point_context_radius_m=_pc_r,
                        point_context_k=_pc_k,
                        emit_pillars=_plc,
                        emit_p2p=_p2p,
                        gf_label_tol=float(cfg["train"].get("gf_label_tol", 0.0)),
                        gf_ground_below=cfg["train"].get("gf_ground_below"),
                        gf_nonground_above=cfg["train"].get("gf_nonground_above"),
                        gf_soft_scale=float(cfg["train"].get("gf_soft_scale", 0.0)))
    # class-balanced sampling: if the split carries per-tile weights (sampling
    # == "weighted"), draw scenes with equal probability each epoch while still
    # covering the full train pool; otherwise plain shuffced sampling.
    weights = split.get("train_weights")
    if weights:
        import numpy as _np
        sc = _np.array(split["train_scenes"])
        per = {int(k): int((sc == k).sum()) for k in _np.unique(sc)}
        epoch_len = len(split["train"])
        sampler = WeightedRandomSampler(weights, num_samples=epoch_len,
                                        replacement=True)
        _train_sampler = sampler
        print(f"[train] weighted sampling: {len(per)} scenes, pool {epoch_len} "
              f"tiles, per-scene counts {per}; each scene ~"
              f"{100.0/len(per):.1f}% of every epoch", flush=True)
    else:
        _train_sampler = None
        print(f"[train] shuffled sampling over {len(split['train'])} tiles",
              flush=True)

    val_ids = split.get("val", [])
    dl_val = None
    scene_of = {}
    try:
        import csv as _csv
        for r in _csv.DictReader(open(P["manifest"])):
            # Use the authoritative scene_name column. preprocess (9-class
            # heuristic) and scene/infer (learned 4-class) both write scene_name
            # consistently with the integer 'scene'. Reading the name directly
            # avoids re-deriving it from the integer with a hardcoded index scheme
            # that mismatched the labels (the 4-class learned set is 0-indexed,
            # the heuristic set is 1-indexed/9-class -> every val label was off).
            scene_of[r["tile_id"]] = r.get("scene_name") or str(r.get("scene", "?"))
    except Exception:
        scene_of = {}
    # scene_of already holds display names; no integer->name remap needed.
    scene_names = None
    if val_ids:
        def _mk_train_loader(nw):
            kw = dict(batch_size=tr["batch_size"], num_workers=nw,
                      pin_memory=True,
                      persistent_workers=(bool(tr.get("persistent_workers",
                                                      False)) and nw > 0),
                      multiprocessing_context=_loader_ctx({**tr,
                                                           "num_workers": nw}),
                      worker_init_fn=_sacrificial_worker if nw > 0 else None,
                      prefetch_factor=(tr.get("prefetch_factor", 2)
                                       if nw > 0 else None),
                      drop_last=True)
            if _train_sampler is not None:
                return DataLoader(ds, sampler=_train_sampler, **kw)
            return DataLoader(ds, shuffle=True, **kw)

        dl = _ResilientLoader(_mk_train_loader, tr["num_workers"], tag="train")

        ds_val = DEMTileDataset(P["prep_root"], val_ids,
                                pixel_size=cfg["projection"]["pixel_size"],
                                out_size=tr["out_size"], n_points=tr["n_points"],
                                drop_page_cache=tr.get("drop_page_cache", "auto"),
                                emit_support=True,
                                augment=False,
                                radiometry=cfg["model"].get("generator_radiometry", True),
                        cover_dilate_m=cfg.get("infer", {}).get("cover_dilate_m", 5.0),
                                point_context_radius_m=_pc_r,
                                point_context_k=_pc_k,
                                emit_pillars=_plc,
                        emit_p2p=_p2p,
                        gf_label_tol=float(cfg["train"].get("gf_label_tol", 0.0)),
                        gf_ground_below=cfg["train"].get("gf_ground_below"),
                        gf_nonground_above=cfg["train"].get("gf_nonground_above"),
                        gf_soft_scale=float(cfg["train"].get("gf_soft_scale", 0.0)))
        def _mk_val_loader(nw):
            return DataLoader(ds_val, batch_size=tr["batch_size"],
                              shuffle=False, num_workers=nw, pin_memory=True,
                              worker_init_fn=(_sacrificial_worker
                                              if nw > 0 else None),
                              multiprocessing_context=_loader_ctx(
                                  {**tr, "num_workers": nw}))
        dl_val = _ResilientLoader(_mk_val_loader,
                                  int(tr.get("val_workers",
                                             min(tr["num_workers"], 8))),
                                  tag="val")
        print(f"[train] validation on {len(val_ids)} held-out tiles "
              f"every {tr.get('val_every', 10)} epochs", flush=True)

    use_radio = cfg["model"].get("generator_radiometry", True)
    in_ch = 3 if use_radio else 1          # depth (+ intensity + returns)
    model = E2EDEMGF(point_theta=cfg["model"].get("point_theta", False), point_context=cfg["model"].get("point_context", False), point_context_radius_m=cfg["model"].get("point_context_radius_m", 10.0), point_context_k=cfg["model"].get("point_context_k", 32), encoder=cfg["model"].get("encoder", "projection"), pillar_dim=cfg["model"].get("pillar_dim", 32), p2p_meanflow=cfg["model"].get("p2p_meanflow", False), mf_hidden=cfg["model"].get("mf_hidden", 128), gf_classifier=cfg["model"].get("gf_classifier", False), gf_temporal=cfg["model"].get("gf_temporal", False), theta_extra_radiometry=cfg["model"].get("theta_extra_radiometry", False), base=cfg["model"]["base"],
                     learn_threshold=cfg["model"]["learn_threshold"],
                     theta_min=cfg["model"]["theta_min"],
                     theta_max=cfg["model"]["theta_max"],
                     in_ch=in_ch).to(dev)
    if cfg["model"].get("encoder", "projection") == "pillar":
        print(f"[train] generator in_ch="
              f"{int(cfg['model'].get('pillar_dim', 32))} "
              f"(learned pillar projection -- raw returns in, "
              f"dynamic voxelization, no cap)", flush=True)
    else:
        print(f"[train] generator in_ch={in_ch} "
              f"({'depth+intensity+returns' if use_radio else 'depth only'})",
              flush=True)
    mem_fmt = (torch.channels_last if (tr.get("channels_last", True) and not faithful)
               else torch.contiguous_format)
    model = model.to(memory_format=mem_fmt)

    warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*before.*optimizer.step.*")
    DIAG = tr.get("diag", False)           # first-non-finite tracer (no math change)
    use_compile = tr.get("compile", True) and not faithful
    if DIAG and tr.get("diag_force_eager", True):
        # The config's diag_force_eager knob was previously never read, so turning
        # `diag` on did NOT disable torch.compile and tracebacks still pointed into
        # fused graphs. Honour it here: while diagnosing non-finite values, run the
        # generator/discriminator eager so the first-non-finite tracer reports exact
        # Python line numbers. No effect on the trained model's maths.
        use_compile = False
    if use_compile:
        # ResBlock.forward is reused at 5 channel widths x {bf16 train, fp32 val}
        # -> up to 10 graph specializations. Default recompile cap (8) overflows
        # and silently falls back to eager. Raise it so every variant compiles.
        try:
            import torch._dynamo as _dyn
            for _a in ("recompile_limit", "cache_size_limit"):
                if hasattr(_dyn.config, _a):
                    setattr(_dyn.config, _a, 64)
        except Exception:
            pass
        # Eq.8 needs TWO autograd.grad() passes (retain_graph=True) w.r.t. the
        # generator's last-layer weight. Compiling the WHOLE generator fuses its
        # backward into one AOTAutograd graph that does not support being
        # traversed twice -> silent NaNs. Fix: compile only the heavy *inner*
        # blocks of the generator (ResBlocks / ESIA / attention), leaving the
        # top-level forward + head in eager. The autograd graph the lambda grads
        # traverse is then eager (double-grad-safe), while the expensive compute
        # is still compiled. The discriminator is fully compiled (lambda never
        # differentiates through it). The math is UNCHANGED.
        try:
            import torch._functorch.config as _fc
            _fc.donated_buffer = False
        except Exception:
            pass
        g = model.gen
        for m in (g.stem,
                  g.e1a, g.e1b, g.d1, g.e2a, g.e2b, g.d2,
                  g.e3a, g.e3b, g.d3, g.e4a, g.attn, g.e4b, g.d4,
                  g.e5a, g.e5b, g.e5c, g.esia1, g.cmid,
                  g.r1, g.r1b, g.esia2, g.c2,
                  g.r2, g.r2b, g.c3, g.r3, g.r3b, g.c4,
                  g.r4, g.r4b):
            m.compile()
        gen = model.gen                       # top-level forward stays eager
        disc = torch.compile(model.disc)
    else:
        gen = model.gen
        disc = model.disc

    # Generator trained by rec + lambda*adv ONLY (paper). The learnable theta
    # head is a SEPARATE module with its OWN optimizer, trained by the soft-GF
    # loss on a DETACHED DEM -> theta adapts to the DEM without reshaping it.
    if _p2p:
        if getattr(model, "mf", None) is None:
            raise RuntimeError(
                "config requests p2p_meanflow=true but the model was "
                "built without the head (ctor wiring regression)")
        print("[model] P2P MeanFlow head ON "
              f"(hidden={cfg['model'].get('mf_hidden', 128)}; "
              "one-step eval; GF rule |dz_hat| < theta_scalar; "
              "point panels + point metrics)", flush=True)
    if cfg["model"].get("gf_classifier", False):
        if getattr(model, "gfc", None) is None:
            raise RuntimeError("gf_classifier=true but head missing "
                               "(ctor wiring regression)")
        print("[model] GF classifier head ON (learned ground decision "
              "replaces the residual-threshold rule; conditioner frozen "
              "per-step)", flush=True)
        if getattr(model, "gf_temporal", False):
            print("[model] temporal prior ON: prev-epoch DTM residual + "
                  "change gate + availability mask feed the classifier "
                  "(masked sentinel where no earlier survey exists)",
                  flush=True)
    optGF = (torch.optim.AdamW(model.gfc.parameters(), lr=1e-3,
                               weight_decay=0.0)
             if getattr(model, "gfc", None) is not None else None)
    _init_from = cfg["train"].get("init_from")
    if _init_from:
        import os as _os
        if not _os.path.exists(_init_from):
            raise RuntimeError(f"init_from set but missing: {_init_from}")
        _ick = torch.load(_init_from, map_location=dev,
                          weights_only=False)
        _msd = model.state_dict()
        _isd = {k: v for k, v in _ick["model"].items()
                if (k.startswith("gen.") or k.startswith("pillar."))
                and k in _msd and _msd[k].shape == v.shape}
        model.load_state_dict(_isd, strict=False)
        print(f"[model] warm-start conditioner from {_init_from}: "
              f"{len(_isd)} tensors (gen+pillar; epoch "
              f"{_ick.get('epoch')})", flush=True)
    _gen_params = (list(model.gen.parameters())
                   + (list(model.pillar.parameters())
                      if getattr(model, "pillar", None) is not None
                      else [])
                   + (list(model.mf.parameters())
                      if getattr(model, "mf", None) is not None
                      else []))
    optG = torch.optim.Adam(_gen_params, lr=tr["lr"],
                            betas=tuple(tr["betas"]))
    optD = torch.optim.Adam(model.disc.parameters(), lr=tr["lr"],
                            betas=tuple(tr["betas"]))
    schG = torch.optim.lr_scheduler.CosineAnnealingLR(optG, tr["epochs"], tr["lr_min"])
    schD = torch.optim.lr_scheduler.CosineAnnealingLR(optD, tr["epochs"], tr["lr_min"])
    # theta heads: SEPARATE optimiser (disjoint parameters; with Adam the
    # joint loss weight is therefore irrelevant -- unit weight, no tuning).
    # Covers the field AND, when enabled, the per-point head.
    _th_params = ((list(model.thresh.parameters())
                   + (list(model.point_head.parameters())
                      if getattr(model, "point_theta", False) else []))
                  if getattr(model, "thresh", None) is not None else [])
    optTH = (torch.optim.Adam(_th_params, lr=tr["lr"],
                              betas=tuple(tr["betas"]))
             if getattr(model, "thresh", None) is not None else None)
    schTH = (torch.optim.lr_scheduler.CosineAnnealingLR(
                 optTH, tr["epochs"], tr["lr_min"])
             if optTH is not None else None)

    out = Path(P["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    amp = tr.get("amp_bf16", True) and not faithful
    autocast = lambda: torch.autocast(device_type=dev.split(":")[0],
                                      dtype=torch.bfloat16, enabled=amp)
    step = 0
    best_macro = -1.0   # best mean-per-scene OA (balanced selection)
    start_ep = 0
    # ---- auto-resume from <out>/last.pt (full training state, written every
    # epoch below). train.resume: auto (default) continues when the file
    # exists; false forces a fresh start. fit_threshold/evaluate read only
    # ["model"], so the extra keys stay backward compatible.
    _resume = str(tr.get("resume", "auto")).lower()
    _lastp = out / "last.pt"
    # train.resume_from: start from the WEIGHTS of any checkpoint (best.pt /
    # a rescued snapshot), with FRESH optimisers/schedulers/epoch counter.
    # Recovery path after a collapse: the poisoned last.pt is bypassed.
    _rfrom = tr.get("resume_from")
    if _rfrom:
        ckf = torch.load(_rfrom, map_location=dev, weights_only=False)
        model.load_state_dict(ckf["model"] if "model" in ckf else ckf)
        print(f"[resume_from] loaded WEIGHTS ONLY from {_rfrom} "
              f"(epoch {ckf.get('epoch', '?')}); optimisers/schedulers/epoch "
              f"counter start fresh. Auto-resume from last.pt is bypassed "
              f"this launch.", flush=True)
        _resume = "false"
    if _resume not in ("false", "0", "no", "off") and not _lastp.exists():
        try:
            _nent = len(list(out.iterdir())) if out.exists() else -1
        except Exception:
            _nent = -1
        print(f"[resume] no checkpoint at {_lastp} -- starting fresh "
              f"(epoch 1; run dir entries: {_nent})", flush=True)
    if _resume not in ("false", "0", "no", "off") and _lastp.exists():
        try:
            ck = torch.load(_lastp, map_location=dev, weights_only=False)
            model.load_state_dict(ck["model"])
            if "optG" in ck:
                optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
                if optGF is not None and ck.get("optGF") is not None:
                    optGF.load_state_dict(ck["optGF"])
                schG.load_state_dict(ck["schG"]); schD.load_state_dict(ck["schD"])
            step = int(ck.get("step", 0))
            best_macro = float(ck.get("best_macro", best_macro))
            start_ep = int(ck.get("epoch", 0))
            if optTH is not None and ck.get("optTH"):
                try:
                    optTH.load_state_dict(ck["optTH"])
                    schTH.load_state_dict(ck["schTH"])
                except Exception:
                    pass   # older checkpoint without theta state
            print(f"[resume] {_lastp} -> continuing at epoch {start_ep+1} "
                  f"(step {step}, best macro-OA {best_macro:.2f})", flush=True)
        except Exception as _e:
            print(f"[resume] failed ({type(_e).__name__}: {_e}) -- starting "
                  f"fresh", flush=True)
    import csv as _csv
    try:
        from e2e_dem_gf.utils.runlog import save_run_snapshot
        save_run_snapshot(out, cfg)            # config_used.yaml + run_info.json
    except Exception:
        pass
    # APPEND so an accidental restart can't wipe loss history; header only
    # when the file is new/empty. (Start a fresh run dir for a fresh run.)
    _slp = out / "step_losses.csv"
    _slnew = (not _slp.exists()) or _slp.stat().st_size == 0
    steplog = open(_slp, "a", newline="")
    _sw = _csv.writer(steplog)
    if _slnew:
        _sw.writerow(["step", "epoch", "rec", "adv", "lam", "D"])
    theta_scalar = cfg.get("infer", {}).get("theta_scalar", 0.5)
    # ---- joint theta (detached probe; our extension -- see DEVIATIONS) ----
    _joint = (bool(tr.get("joint_theta", False))
              and getattr(model, "thresh", None) is not None)
    _joint = _joint and (getattr(model, "thresh", None) is not None)
    _ls = cfg.get("loss", {})
    _w_tv = float(_ls.get("w_tv", tr.get("w_tv", 0.05)))
    _gf_margin = float(_ls.get("gf_margin", tr.get("gf_margin", 0.0)))
    if _joint:
        print("[train] joint theta ON: the threshold head trains alongside "
              "the generator as a DETACHED probe (detached DEM, detached "
              "features -- zero gradient into the generator); validation "
              "OA/mIoU use the LEARNED field from epoch 1.", flush=True)
        if getattr(model, "point_theta", False):
            print("[train] point-theta ON: each return carries its own "
                  "threshold theta_i = f(theta_field, inputs@xy, own "
                  "intensity, own n_returns) -- residual enters the LOSS, "
                  "never the features; same per-point hinge, detached from "
                  "the generator and the field; classification uses "
                  "theta_i from epoch 1.", flush=True)
    # conflict-projected updates: the coefficient-free stabiliser. See
    # losses.project_out_conflict. _surg_c/_surg_n report the per-epoch
    # firing rate on the epoch line ("proj x%"); the paper-regime prediction
    # is ~0% with a weak discriminator, rising only where flares would occur.
    _surgery = bool(tr.get("adv_grad_surgery", False))
    _surg_n, _surg_c = 0, 0
    use_bar = tr.get("progress", True)
    steps_per_epoch = max(1, len(dl))
    try:
        from tqdm import tqdm
    except Exception:
        tqdm = None; use_bar = False
    # VQGAN [48] warm-up: lambda=0 for the first disc_warmup_epochs (>=1 epoch per
    # [48]'s rule of thumb), expressed in epochs so it scales with dataset/batch size.
    _spe = max(1, len(dl))
    if tr.get("disc_start_steps", 0) and tr["disc_start_steps"] > 0:
        _disc_start = int(tr["disc_start_steps"])
    else:
        _disc_start = int(tr.get("disc_warmup_epochs", 1)) * _spe
    tr["disc_start_steps"] = _disc_start
    print(f"[train] {_mem_status()} at startup; per-epoch watermark is "
          f"appended to each epoch line", flush=True)
    try:
        with open("/proc/self/oom_score_adj", "w") as _fh:
            _fh.write("-500")
        print("[train] main process oom_score_adj=-500 (workers are the "
              "preferred, recoverable victims)", flush=True)
    except Exception:
        print("[train] could not lower main oom_score_adj (unprivileged); "
              "worker-side adj still applies", flush=True)
    if _disc_start > 0:
        print(f"[train] adversary warm-up: lambda=0 for {_disc_start} steps "
              f"(~{_disc_start/_spe:.1f} epochs); then adaptive-lambda adversary engages",
              flush=True)
    else:
        print("[train] adversary active from step 0 (paper-faithful): adaptive "
              "lambda (Eq.8) clamped [0,3.5], decays to 0 as reconstruction improves",
              flush=True)

    for ep in range(start_ep, tr["epochs"]):
        model.train(); t0 = time.time(); run = {}
        bar = (tqdm(total=steps_per_epoch, desc=f"epoch {ep+1}/{tr['epochs']}",
                    unit="batch", dynamic_ncols=True, leave=False)
               if use_bar else None)
        last_log = t0
        for bi, batch in enumerate(dl):
            x = batch["input"].to(dev, memory_format=mem_fmt, non_blocking=True)
            gt = batch["gt"].to(dev, memory_format=mem_fmt, non_blocking=True)
            # Belt-and-suspenders: the dataset now fills GT voids, but a single
            # NaN reaching disc(gt) corrupts every discriminator weight in one
            # step, so guarantee finiteness before any conv sees the target.
            gt = torch.nan_to_num(gt)
            ztop = batch["ztop"].to(dev, non_blocking=True)
            xy = batch["xy_pix"].to(dev, non_blocking=True)
            pz = batch["pz"].to(dev, non_blocking=True)
            gg = batch["gt_ground"].to(dev, non_blocking=True)
            pv = batch.get("pt_valid")
            pv = pv.to(dev, non_blocking=True) if pv is not None else None

            with autocast():
                _ppt = _pp_from(batch, dev)
                _xg = x
                if _ppt is not None and getattr(model, "pillar", None) is not None:
                    # learned projection runs OUTSIDE the compiled Generator
                    # graph (tiny MLP + scatter). Only the GENERATOR consumes
                    # the pseudo image; x keeps the rasters so the theta-extra
                    # and per-point feature paths see real radiometry (D is
                    # unconditional and touches neither).
                    _xg = model.pillar(_ppt[0], _ppt[1], _ppt[2],
                                       x.shape[0], x.shape[-2:])
                feats = gen(_xg)
                Y = feats["Y"]
            # void mask (1 = measured/point-supported, 0 = no-data void). Used to
            # exclude voids from BOTH the reconstruction loss and the adversary.
            gmask = batch.get("gt_mask")
            gmask = gmask.to(dev, non_blocking=True) if gmask is not None else None

            # Zero the void pixels IDENTICALLY in the real GT and the generated DEM
            # before the discriminator. A PatchGAN convolves over the whole tile and
            # cannot mask single pixels, so this is how voids are "ignored": with
            # both real and fake set to 0 there, the void regions carry no real/fake
            # signal (the discriminator is blind to them) and the generator gets no
            # adversarial gradient where there is no measured ground -- rather than
            # being pushed to match a fabricated fill. (Mirrors GroundDiff's
            # zero-out of invalid regions, but applied symmetrically to real+fake.)
            def _void_zero(t):
                return t if gmask is None else torch.where(gmask > 0.5, t,
                                                           torch.zeros_like(t))
            # VQGAN/Esser [48] (which the paper follows) delays the
            # discriminator until reconstruction is trained: disc_factor=0
            # for the first disc_start_steps, then the adversary engages.
            adv_on = step >= tr.get("disc_start_steps", 0)
            if DIAG:
                with torch.no_grad():
                    ok = (_finite("input(in)", x, ep, bi)
                          and _finite("Y(gen out)", Y, ep, bi,
                                      f"Y range [{Y.float().min():.3f},{Y.float().max():.3f}]")
                          and _finite("Yc1", feats["Yc1"], ep, bi)
                          and _finite("Yc2", feats["Yc2"], ep, bi)
                          and _finite("feat", feats["feat"], ep, bi))
                if not ok:
                    print("[NaN] generator output already non-finite -> "
                          "weights corrupted by a PRIOR step's update.", flush=True)
                    raise SystemExit(2)

            # ---- Discriminator ----
            if adv_on:
                with autocast():
                    d_real = disc(_void_zero(gt))
                    d_fake = disc(_void_zero(Y.detach()))
                lossD = L.hinge_d_loss(d_real.float(), d_fake.float())
                if torch.isfinite(lossD):
                    optD.zero_grad(set_to_none=True); lossD.backward(); optD.step()
                else:
                    # never apply a non-finite update -- that permanently NaNs the
                    # discriminator and then the whole run. Drop this batch's step.
                    optD.zero_grad(set_to_none=True)
            else:
                lossD = torch.zeros((), device=dev)

            # ---- Generator (paper: rec + lambda*adv only) ----
            out_g = {k: feats[k] for k in ("Y", "Yc1", "Yc2")}
            rec = L.multiscale_recon({k: v.float() for k, v in out_g.items()},
                                     gt.float(), mask_full=gmask)
            if adv_on:
                with autocast():
                    d_fake_g = disc(_void_zero(Y))
                adv = L.hinge_g_loss(d_fake_g.float())
                lam = L.adaptive_adv_weight(rec, adv, model.gen.last_layer())
            else:
                adv = torch.zeros((), device=dev); lam = torch.zeros((), device=dev)

            if DIAG:
                for nm, val in (("rec", rec), ("adv", adv), ("lam", lam)):
                    if torch.is_tensor(val) and not torch.isfinite(val).all():
                        print(f"\n[NaN] ep{ep+1} step{bi}: generator term '{nm}' "
                              f"non-finite (rec={float(rec) if torch.isfinite(rec).all() else 'nan'}, "
                              f"adv={'nan' if (torch.is_tensor(adv) and not torch.isfinite(adv).all()) else float(adv) if torch.is_tensor(adv) else adv}, "
                              f"lam={'nan' if (torch.is_tensor(lam) and not torch.isfinite(lam).all()) else float(lam) if torch.is_tensor(lam) else lam})",
                              flush=True)
                        raise SystemExit(2)
            # Generator is trained by rec + lambda*adv exactly as the paper
            # specifies; the only modification to its update is the
            # conflict projection below (see DEVIATIONS). The theta head is
            # NOT part of this update -- it trains separately on detached
            # quantities after the generator step.
            _mf_loss = rec.detach() * 0.0
            if _mf_w > 0.0 and "pp_dz" not in batch:
                raise RuntimeError("p2p_meanflow active but batch "
                                   "lacks pp_dz (emit wiring broke)")
            if (_mf_w > 0.0 and getattr(model, "mf", None) is not None
                    and _ppt is not None and "pp_dz" in batch):
                with torch.autocast(device_type=("cuda" if x.is_cuda
                                                 else "cpu"),
                                    enabled=False):
                    _mf_loss = model.mf.loss(
                        feats["feat"].float(), _ppt[0].float(),
                        _ppt[1].float(), _ppt[2],
                        batch["pp_dz"].to(dev,
                                          non_blocking=True).float(),
                        batch["pp_dzm"].to(dev,
                                           non_blocking=True).float(),
                        batch["ztop"].to(dev,
                                         non_blocking=True).float())
            _gf_loss = rec.detach() * 0.0
            if _gf_w > 0.0 and getattr(model, "gfc", None) is not None:
                with torch.autocast(device_type=("cuda" if x.is_cuda
                                                 else "cpu"),
                                    enabled=False):
                    _ztb = batch["ztop"].to(dev, non_blocking=True).float()
                    _dm = denorm(feats["Y"].detach().float(), _ztb)
                    _xyb = batch["xy_pix"].to(dev, non_blocking=True).float()
                    _pzb = batch["pz"].to(dev, non_blocking=True).float()
                    _rb = _pzb - sample_raster(_dm, _xyb)
                    _znb = (2.0 * _pzb / _ztb[:, None].clamp(min=1e-3)
                            - 1.0)
                    _exb = None
                    if model.gf_temporal and "pp_prevdtm" in batch:
                        _pvdb = batch["pp_prevdtm"].to(
                            dev, non_blocking=True).float()
                        _pvob = batch["pp_prevok"].to(
                            dev, non_blocking=True).float()
                        _exb = torch.stack(
                            [(_pzb - _pvdb) * _pvob / 10.0,
                             (_pvdb - sample_raster(_dm, _xyb))
                             * _pvob / 10.0,
                             _pvob], -1)
                    _lg = model.gf_logits(
                        feats["feat"].detach().float(), _xyb, _rb, _znb,
                        batch["pt_inten"].to(dev,
                                             non_blocking=True).float(),
                        batch["pt_nret"].to(dev,
                                            non_blocking=True).float(),
                        extra=_exb)
                    _pvb = batch["pt_valid"].to(dev,
                                                non_blocking=True) > 0.5
                    if not hasattr(model, "_gf_diag"):
                        model._gf_diag = 0
                    if model._gf_diag % 2000 == 0 and bool(_pvb.any()):
                        _ggb = batch["gt_ground"].to(dev) > 0.5
                        _g1 = _rb[_pvb & _ggb]
                        _g0 = _rb[_pvb & ~_ggb]
                        print(f"[gf-diag step {model._gf_diag}] pos_rate="
                              f"{float(_ggb[_pvb].float().mean()):.3f}  "
                              f"resid med G="
                              f"{float(_g1.median()) if _g1.numel() else float('nan'):+.2f}"
                              f" NG="
                              f"{float(_g0.median()) if _g0.numel() else float('nan'):+.2f}"
                              f" m", flush=True)
                    model._gf_diag += 1
                    if bool(_pvb.any()):
                        _gf_loss = (torch.nn.functional
                                    .binary_cross_entropy_with_logits(
                                        _lg[_pvb],
                                        batch["gt_ground"].to(
                                            dev, non_blocking=True)
                                        .float()[_pvb]))
                        # Self-contained head update: decoupled from the
                        # GAN optimiser choreography entirely (features
                        # are detached -> this backward touches ONLY the
                        # head). Verified at first step: weights MUST
                        # change or the run refuses to continue.
                        optGF.zero_grad(set_to_none=True)
                        _gf_loss.backward()
                        if model._gf_diag == 1:
                            _w0 = model.gfc[1].weight.detach().clone()
                        optGF.step()
                        if model._gf_diag == 1:
                            _dw = float((model.gfc[1].weight.detach()
                                         - _w0).norm())
                            if _dw == 0.0:
                                raise RuntimeError(
                                    "GF head update did not change "
                                    "weights -- optimiser path broken")
                            print(f"[gf-diag] head update verified "
                                  f"(|dW|={_dw:.2e})", flush=True)
                        _gf_loss = _gf_loss.detach()
            lossG = rec + lam * adv + _mf_w * _mf_loss
            if torch.isfinite(lossG):
                if _surgery and lam > 0 and torch.isfinite(adv):
                    # Conflict-projected update: both gradients over the
                    # generator; if the adversarial one opposes
                    # reconstruction, its opposing component is removed by
                    # exact projection (sign-triggered, no constants). Every
                    # realized step is then a reconstruction descent
                    # direction, so discriminator strength can no longer
                    # convert into DEM drift at any step budget.
                    _params = [q for q in model.gen.parameters()
                               if q.requires_grad]
                    _gr = torch.autograd.grad(rec, _params,
                                              retain_graph=True,
                                              allow_unused=True)
                    _ga = torch.autograd.grad(lam * adv, _params,
                                              allow_unused=True)
                    _ga, _conf = L.project_out_conflict(_gr, _ga)
                    _surg_n += 1
                    _surg_c += int(_conf)
                    optG.zero_grad(set_to_none=True)
                    for q, a, b in zip(_params, _gr, _ga):
                        if a is None and b is None:
                            continue
                        q.grad = ((a if a is not None else 0)
                                  + (b if b is not None else 0))
                    optG.step()
                else:
                    optG.zero_grad(set_to_none=True)
                    lossG.backward()
                    optG.step()
            else:
                # same safety net for the generator: a non-finite lossG must not
                # be backpropagated into the weights.
                optG.zero_grad(set_to_none=True)

            # ---- joint theta: detached probe (our extension) ----
            # Same batches, but residuals against a DETACHED DEM and a head
            # fed DETACHED trunk features: zero gradient reaches the
            # generator, so DEM training is identical to the paper(+
            # projection), while OA/mIoU at every validation reflect the
            # real learned threshold. Hinge + TV are the stage-2 definitions
            # unchanged; unit weight (disjoint params + Adam).
            if _joint:
                _xyj = batch["xy_pix"].to(dev, non_blocking=True)
                _pzj = batch["pz"].to(dev, non_blocking=True)
                _ggj = batch["gt_ground"].to(dev, non_blocking=True)
                _pvj = batch["pt_valid"].to(dev, non_blocking=True)
                _ztj = batch["ztop"].to(dev, non_blocking=True)
                _demj = denorm(feats["Y"].detach().float(), _ztj)
                _xe = model.theta_extra(x)
                _thj = model.thresh(feats["feat"].detach().float(),
                                    extra=(_xe.detach().float()
                                           if _xe is not None else None))
                lossT = (gf_hinge_loss(_demj, _thj, _xyj, _pzj, _ggj,
                                       margin=_gf_margin, weight=_pvj)
                         + _w_tv * tv_loss(_thj))
                if getattr(model, "point_theta", False):
                    # per-POINT hinge: same supervision, the point's own
                    # threshold. Field input DETACHED so the field keeps
                    # its clean hinge+TV objective; DEM already detached.
                    _vj, _arj = point_theta_inputs(
                        _demj, _thj.detach(), x.detach().float(), _xyj,
                        _pzj,
                        batch["pt_inten"].to(dev, non_blocking=True).float(),
                        batch["pt_nret"].to(dev, non_blocking=True).float())
                    _nbj = batch.get("nbr_feat"); _nmj = batch.get("nbr_mask")
                    if _nbj is not None:
                        _nbj = _nbj.to(dev, non_blocking=True).float()
                        _nmj = _nmj.to(dev, non_blocking=True).float()
                    lossT = lossT + gf_hinge_from_resid(
                        _arj, model.point_head(_vj, nbr=_nbj, nbr_mask=_nmj),
                        _ggj, margin=_gf_margin, weight=_pvj)
                if torch.isfinite(lossT):
                    optTH.zero_grad(set_to_none=True)
                    lossT.backward()
                    optTH.step()

            step += 1
            if step % int(tr.get("mem_log_every", 1000)) == 0:
                print(f"  [mem step {step}] {_mem_status()}", flush=True)
            if step % 50 == 0:
                _sw.writerow([step, ep + 1, f"{float(rec.detach()):.5f}",
                              f"{float(adv.detach()) if torch.is_tensor(adv) else adv:.5f}",
                              f"{float(lam.detach()) if torch.is_tensor(lam) else lam:.5f}",
                              f"{float(lossD.detach()) if torch.is_tensor(lossD) else lossD:.5f}"])
                steplog.flush()
            for k, v in {"rec": rec, "adv": adv, "D": lossD, "lam": lam}.items():
                run[k] = run.get(k, 0.0) + (float(v.detach())
                                            if torch.is_tensor(v) else float(v))
            if bar is not None:
                bar.update(1)
                if bi % 20 == 0:
                    bar.set_postfix(
                        mf=f"{float(_mf_loss):.3f}",
                        gf=f"{float(_gf_loss.detach()):.3f}",
                        rec=f"{float(rec.detach()):.3f}",      # instantaneous (this batch)
                        rec_avg=f"{run['rec']/(bi+1):.3f}",
                        adv=f"{float(adv.detach()) if torch.is_tensor(adv) else adv:.3f}",
                        refresh=False)
            elif use_bar is False and (time.time() - last_log) > 30:
                el = time.time() - t0; rate = (bi + 1) / max(el, 1e-9)
                eta = (steps_per_epoch - bi - 1) / max(rate, 1e-9)
                print(f"  [ep {ep+1}] {bi+1}/{steps_per_epoch}  "
                      f"({rate:.1f} batch/s)  rec={run['rec']/(bi+1):.3f}  "
                      f"ETA {eta/60:.1f} min", flush=True)
                last_log = time.time()
        if bar is not None:
            bar.close()
        if step > 0:
            schG.step(); schD.step()
            if schTH is not None:
                schTH.step()
        n = max(1, len(dl))
        msg = "  ".join(f"{k}={run[k]/n:.4f}" for k in run)
        dstate = ("D:warmup" if step < tr.get("disc_start_steps", 0)
                  else "D:on")
        _surg_pct = (100.0 * _surg_c / _surg_n) if _surg_n else 0.0
        print(f"[ep {ep+1}/{tr['epochs']}] {msg}  [{dstate} step {step}]  "
              f"[{_mem_status()}]  [workers {dl.nw}/{dl.nw0} "
              f"deaths {dl.deaths}]  [proj {_surg_pct:.1f}%]  "
              f"({time.time()-t0:.0f}s)", flush=True)
        _surg_n, _surg_c = 0, 0
        _val_now = ((ep + 1) % tr.get("val_every", 10) == 0
                    or ep + 1 == tr["epochs"]
                    or (ep == 0 and tr.get("val_first_epoch", True)))
        if dl_val is not None and _val_now:
            _img_dir = out / "val_images" / f"ep_{ep+1:04d}"
            _n_sc = max(1, len(set(scene_of.values()))) if scene_of else 1
            _vi = int(tr.get("val_images", 8))
            # every validation renders >=1 panel for EVERY scene
            _ips = max(1, round(_vi / _n_sc)) if _vi > 0 else 1
            vm = validate(model, dl_val, dev, autocast, denorm,
                          (None if _joint else theta_scalar),
                          scene_of=scene_of, scene_names=scene_names,
                          img_dir=_img_dir, epoch=ep + 1,
                          pixel_size=cfg["projection"]["pixel_size"],
                          images_per_scene=_ips,
                          theta_range=((float(cfg["model"].get("theta_min", 0.1)),
                                        float(cfg["model"]["theta_max"]))
                                       if cfg["model"].get("theta_max", 0.9)
                                       is not None else None))
            if int(tr.get("val_images", 8)) > 0:
                print(f"[val ep {ep+1}] wrote DEM panels -> {_img_dir}", flush=True)
            print(f"[val ep {ep+1}] OA={vm['OA']:.2f}  mIoU={vm['mIoU']:.2f}  "
                  f"IoU(NG/GR)={vm['IoU1']:.1f}/{vm['IoU2']:.1f}", flush=True)
            if "rmse_median" in vm:
                print(f"[val ep {ep+1}] RMSE  mean={vm['rmse_mean']:.3f}  "
                      f"median={vm['rmse_median']:.3f}  p90={vm['rmse_p90']:.3f} m",
                      flush=True)
                ww = "  ".join(f"{r}m@ztop{z}({sc})" for r, z, sc in vm.get("rmse_worst", []))
                print(f"[val ep {ep+1}] worst tiles: {ww}", flush=True)
            rb = vm.get("robust", {})
            ck = vm.get("ckpt", {})
            if ck:
                print(f"[val ep {ep+1}] CHECKPOINT RMSE @ ground points = "
                      f"{ck['rmse']:.3f} m  (n={ck['n']/1000.0:.0f}k; "
                      f"med={ck.get('med', float('nan')):+.3f}  "
                      f"NMAD={ck.get('nmad', float('nan')):.3f}  "
                      f"|r|>2m {100*ck.get('tail2', 0):.1f}% -- a big "
                      f"RMSE/NMAD gap = label-suspect tail, not model error)",
                      flush=True)
            if rb:
                print(f"[val ep {ep+1}] raster robust: med={rb['med']:+.3f}  "
                      f"NMAD={rb['nmad']:.3f}  Q95={rb['q95']:.3f} m", flush=True)
            st = vm.get("strata")
            if st:
                line = "  |  ".join(f"{b['stratum']} {b['rmse']:.2f} "
                                    f"({100*b['share']:.0f}%)" for b in st)
                print(f"[val ep {ep+1}] RMSE by ground-support: {line}", flush=True)
            for nm, sm in sorted(vm.get("per_scene", {}).items()):
                print(f"        - {nm:12s} OA={sm['OA']:.2f}  "
                      f"mIoU={sm['mIoU']:.2f}  RMSE={sm['RMSE']:.3f} m"
                      + (f"  ckptRMSE={sm['ckpt_RMSE']:.3f} m"
                         f" (med={sm.get('ckpt_med', float('nan')):+.2f}"
                         f" NMAD={sm.get('ckpt_NMAD', float('nan')):.2f}"
                         f" tail2={100*sm.get('ckpt_tail2', 0):.1f}%)"
                         if "ckpt_RMSE" in sm else ""), flush=True)
            ps = vm.get("per_scene", {})
            macro_oa = (sum(m["OA"] for m in ps.values()) / len(ps)
                        if ps else vm["OA"])   # mean over scenes -> balanced
            macro_miou = (sum(m["mIoU"] for m in ps.values()) / len(ps)
                          if ps else vm["mIoU"])
            print(f"[val ep {ep+1}] macro (mean-of-scenes) OA={macro_oa:.2f}  "
                  f"mIoU={macro_miou:.2f}", flush=True)
            # ---- persist validation metrics + refresh curves (best-effort) ----
            try:
                from e2e_dem_gf.utils.runlog import (append_val_metrics,
                                                     write_val_tiles)
                from e2e_dem_gf.viz.curves import (plot_training_curves,
                                                   plot_val_curves)
                append_val_metrics(out, ep + 1, step, vm, macro_oa, macro_miou)
                write_val_tiles(out, ep + 1, vm.get("tiles", []))
                steplog.flush()
                plot_training_curves(out / "step_losses.csv",
                                     out / "curves_train.png")
                plot_val_curves(out / "val_metrics.csv",
                                out / "curves_val.png")
                print(f"[val ep {ep+1}] saved: val_metrics.csv/.jsonl, "
                      f"val_tiles/ep_{ep+1:04d}.csv, curves_train.png, "
                      f"curves_val.png", flush=True)
            except Exception as _e:
                print(f"[val ep {ep+1}] metric persistence skipped "
                      f"({type(_e).__name__}: {_e})", flush=True)
            if macro_oa > best_macro:
                best_macro = macro_oa
                torch.save({"model": model.state_dict(), "epoch": ep + 1,
                            "cfg": cfg, "val": vm, "macro_oa": macro_oa},
                           out / "best.pt")
                print(f"[val ep {ep+1}] new best macro-OA={macro_oa:.2f} "
                      f"-> best.pt", flush=True)
            model.train()
        # full training state EVERY epoch -> a crash costs at most one epoch.
        # Written atomically (tmp + replace) so an interrupt cannot corrupt
        # the resume point. ["model"] key unchanged for fit_threshold/evaluate.
        _st = {"model": model.state_dict(), "optG": optG.state_dict(), "optGF": (optGF.state_dict() if optGF is not None else None),
               "optD": optD.state_dict(), "schG": schG.state_dict(),
               "schD": schD.state_dict(), "epoch": ep + 1, "step": step,
               "best_macro": best_macro, "cfg": cfg,
               "optTH": (optTH.state_dict() if optTH is not None else None),
               "schTH": (schTH.state_dict() if schTH is not None else None)}
        _tmpp = out / "last.pt.tmp"
        torch.save(_st, _tmpp)
        os.replace(_tmpp, out / "last.pt")
        if (ep + 1) % tr["ckpt_every"] == 0 or ep + 1 == tr["epochs"]:
            torch.save({"model": model.state_dict(), "epoch": ep + 1,
                        "cfg": cfg}, out / f"ckpt_{ep+1:04d}.pt")
    print("[done] training complete")


if __name__ == "__main__":
    main()
