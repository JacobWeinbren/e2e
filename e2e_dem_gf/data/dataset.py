"""Torch Dataset for the DEM-generation GAN.

Consumes per-tile caches written by preprocess:
  depth_full.npy [metres], gt_dem_full.npy [metres], pts.npz (xyz+labels), and
  -- when radiometry is enabled -- intensity_full.npy and returns_full.npy
  (already normalised: intensity is a gain-invariant z-score in [-1,1], returns
  is a multi-return fraction in [0,1]). Per __getitem__:
  * random square (or, per paper, unequal H/W) crop in [crop_min,crop_max] m
  * bilinear resize the depth/GT and the radiometry channels to out_size (256)
  * normalise the DEPTH channel to [-1,1] by the crop's z_top (Eq.1 of the
    paper); radiometry channels are passed through (already normalised)
  * stack input = [depth(, intensity, returns)] -> (C,H,W), matching the
    generator's in_ch. Radiometry now rides as IMAGE CHANNELS, so rotations/
    flips transform it together with the depth (it is no longer per-point).
  * subsample N points (pixel coords in the out grid, z, ground label) to
    supervise the learnable threshold field (threshold_head.gf_hinge_loss).
Depth/radiometry rasters are cached, so the projection runs once, not per epoch.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
from .radiometry import (intensity_stats, normalize_intensity,
                         nreturns_features)
import torch
from e2e_dem_gf.utils.metrics import ground_support_dist
from torch.utils.data import Dataset
import torch.nn.functional as F
from .gt_dtm import coverage_from_pixels


class DEMTileDataset(Dataset):
    def __init__(self, prep_root, split_ids, pixel_size=0.5, out_size=256,
                 crop_min_m=192.0, crop_max_m=384.0, n_points=8192,
                 augment=True, ground_class=2, radiometry=True,
                 emit_support=False, drop_page_cache="auto",
                 cover_dilate_m=5.0,
                 point_context_radius_m=None, point_context_k=0,
                 emit_pillars=False, emit_p2p=False, gf_label_tol=0.0,
                 gf_ground_below=None, gf_nonground_above=None,
                 gf_soft_scale=0.0):
        self.root = Path(prep_root)
        self.ids = list(split_ids)
        self.px = pixel_size
        # column-attention context (CHANGES #47): r in METRES, lateral
        # cylinder, unbounded z; k = max neighbours (None/0 disables).
        self.ctx_r = (float(point_context_radius_m)
                      if point_context_radius_m else None)
        self.ctx_k = int(point_context_k or 0)
        # CHANGES #49 (dynamic voxelization, MVF Zhou et al. 2020): emit
        # ALL raw points per crop (pp_xy out-grid coords + pp_attr [z_n,
        # inten, n_norm]); variable length, concatenated flat by
        # pp_collate with a per-sample batch index. No cap, no padding,
        # no stochastic dropout -- deterministic by construction.
        self.emit_pp = bool(emit_pillars)
        # CHANGES #52: per-point paired displacement targets for the
        # MeanFlow head: dz = z - GT_TIN(x, y) at every emitted point
        # (metres; NaN-void GT cells masked out).
        self.emit_p2p = bool(emit_p2p)
        self.out = out_size
        self.cmin = int(crop_min_m / pixel_size)
        self.cmax = int(crop_max_m / pixel_size)
        self.n_points = n_points
        self.augment = augment
        self.gcls = ground_class
        # emit the ground-support distance raster (EDT, ~11 ms/item).
        # Only the VALIDATION loader needs it (stratified reporting +
        # panel hatching); training never consumes it, so train loaders
        # skip both the EDT and the extra (1,out,out) tensor per item.
        self.emit_support = bool(emit_support)
        # 'auto': fadvise(DONTNEED) the tile's files after reading WHEN the
        # cgroup is >85% full -- cache hits (hot Mountain tiles re-drawn ~29x
        # per epoch by the weighted sampler) are kept while there is room,
        # shed when the OOM-race zone approaches. 'always'/'never' force it.
        self.drop_page_cache = str(drop_page_cache).lower()
        self.radiometry = radiometry
        self.cover_dilate_m = cover_dilate_m   # void-mask dilation radius (m)
        # When >0, the per-point GF target is derived from the EA DTM:
        # a return is 'ground' iff |z - EA_DTM(x,y)| < gf_label_tol (m),
        # replacing the (unreliable/absent) class-2 field. The learned
        # head still DECIDES from residual+intensity+returns; this only
        # supplies what it is scored against.
        self.gf_label_tol = float(gf_label_tol or 0.0)
        # confident band: label only the unambiguous returns. ground if
        # height above the EA DTM <= gf_ground_below; non-ground if
        # >= gf_nonground_above; the zone between is left UNLABELLED so
        # the adaptive per-point theta head learns it from terrain.
        self.gf_ground_below = (None if gf_ground_below is None
                                else float(gf_ground_below))
        self.gf_nonground_above = (float(gf_nonground_above)
                                   if gf_nonground_above is not None else 2.0)
        # SOFT target (preferred): groundness = 1 within gf_ground_below of
        # the EA DTM, then exp(-(excess/gf_soft_scale)^2) above -- a smooth
        # decay, NO hard non-ground cutoff. The decay tail itself supplies
        # the non-ground pressure for the hinge, and the per-point head
        # (intensity/returns/neighbours) shifts the boundary per terrain.
        self.gf_soft_scale = float(gf_soft_scale or 0.0)

    def __len__(self):
        return len(self.ids)

    def _load(self, tid):
        d = self.root / tid
        # Plain read(), deliberately NOT mmap: mmap was tried and made the
        # container OOM FASTER. Streaming 85k distinct tiles fills the cgroup
        # page cache either way, but read()-cache is freely reclaimable under
        # memory pressure, whereas pages actively MAPPED by 16 workers resist
        # reclaim -- the kernel OOM-killed a worker within minutes. read() +
        # crop keeps every charged page trivially evictable.
        depth = np.load(d / "depth_full.npy")          # (H,W) metres
        gt = np.load(d / "gt_dem_full.npy")             # (H,W) metres
        _pvp = d / "prev_dtm_full.npy"          # CHANGES #57: earlier epoch
        prev_full = np.load(_pvp) if _pvp.exists() else None
        z = np.load(d / "pts.npz")
        xyz, lab = z["xyz"], z["labels"]                # labels: 1=NG,0=GR
        # per-POINT attributes (same arrays evaluate.py reads): present in
        # current caches; None-tolerant for old ones (zeros downstream).
        pti = z["intensity"] if "intensity" in z.files else None
        ptr = (z["number_of_returns"] if "number_of_returns" in z.files
               else None)
        H, W = depth.shape
        if self.radiometry:
            ip = d / "intensity_full.npy"; rp = d / "returns_full.npy"
            inten = np.load(ip) if ip.exists() else np.zeros((H, W), np.float32)
            rets = np.load(rp) if rp.exists() else np.zeros((H, W), np.float32)
        else:
            inten = rets = None
        if self.drop_page_cache == "always" or (
                self.drop_page_cache == "auto" and _cgroup_pressure() > 0.85):
            shed = [d / "depth_full.npy", d / "gt_dem_full.npy", d / "pts.npz"]
            if self.radiometry:
                shed += [d / "intensity_full.npy", d / "returns_full.npy"]
            _drop_cache(shed)
        return depth, gt, xyz, lab, inten, rets, pti, ptr, prev_full

    def __getitem__(self, i):
        tid = self.ids[i]
        (depth, gt, xyz, lab, inten, rets, pti, ptr,
         prev_full) = self._load(tid)
        H, W = depth.shape
        # Paper crops patch height & width INDEPENDENTLY in [192,384] m ("can be
        # unequal"), then bilinearly resizes to 256x256 -- also an aspect-ratio
        # augmentation. cmin/cmax are those metres in pixels.
        if self.augment:
            sh = min(H, int(np.random.randint(self.cmin, self.cmax + 1)))
            sw = min(W, int(np.random.randint(self.cmin, self.cmax + 1)))
        else:
            sh = sw = min(H, W)
        r0 = np.random.randint(0, H - sh + 1) if H > sh else 0
        c0 = np.random.randint(0, W - sw + 1) if W > sw else 0
        dc = depth[r0:r0 + sh, c0:c0 + sw]
        gc = gt[r0:r0 + sh, c0:c0 + sw]
        # translate to a per-tile elevation floor so normalisation spans [-1,1]
        # (paper translates the cloud to min-0 before 2*z/ztop-1). NaN-safe:
        # GT-DEM holes must not poison zfloor/ztop.
        dfin = dc[np.isfinite(dc)]; gfin = gc[np.isfinite(gc)]
        zfloor = float(min(dfin.min() if dfin.size else 0.0,
                           gfin.min() if gfin.size else 0.0))
        dc = np.nan_to_num(dc - zfloor, nan=0.0)
        gc = gc - zfloor                              # GT voids are still NaN here
        ztop = float(max(dc.max(), np.nanmax(gc) if gfin.size else 0.0, 1e-3))
        # The GT DEM is NaN at no-data voids (EA water reflects the pulse away;
        # tiles with too few ground returns rasterise to NaN). The reconstruction
        # loss and RMSE exclude these via gt_mask, but the NaN must NOT survive to
        # (a) the bilinear resize -- where it spreads into neighbouring valid
        # cells -- or (b) the discriminator: disc(gt) over a NaN patch returns
        # NaN, the hinge D-loss is NaN, and a SINGLE optimiser step then turns
        # every discriminator weight into NaN. That NaN survives lambda.clamp(),
        # poisons lossG, and corrupts the generator, so loss/metrics get steadily
        # worse epoch over epoch. OpenGF (the paper's data) has no voids, which is
        # why the paper never hit this; EA data does. Fill voids with a finite
        # nearest-neighbour surface so the GT is finite everywhere; gt_mask still
        # removes those pixels from the loss and the RMSE.
        gc = _fill_nan_nearest(gc)

        def _resize(a, mode="bilinear"):
            # explicit crop-sized copy: mmap slices are read-only and
            # torch.from_numpy does not support non-writable arrays
            t = torch.from_numpy(np.array(a, dtype=np.float32))[None, None]
            return F.interpolate(t, size=(self.out, self.out), mode=mode,
                                 align_corners=False)[0, 0]
        depth_n = _norm(_resize(dc), ztop)                          # (out,out)
        gtt = _norm(_resize(gc), ztop)[None]                        # (1,out,out)
        chans = [depth_n]
        if self.radiometry:
            ic = inten[r0:r0 + sh, c0:c0 + sw]
            rc = rets[r0:r0 + sh, c0:c0 + sw]
            chans.append(_resize(ic))                  # already normalised [-1,1]
            chans.append(_resize(rc))                  # multi-return frac [0,1]
        x = torch.stack(chans, 0)                       # (C,out,out)

        # points inside crop -> local pixel coords (source px), then scale to out
        gx = xyz[:, 0] / self.px - c0
        gy = xyz[:, 1] / self.px - r0
        m = (gx >= 0) & (gx < sw) & (gy >= 0) & (gy < sh)
        gx, gy, pz, pl = gx[m], gy[m], xyz[m, 2] - zfloor, lab[m]
        # per-point height above the EA bare-earth: h = z - EA_DTM(x,y)
        # (gc and pz share the zfloor shift). _soft is the SOFT groundness
        # target in [0,1]; _grd/_amb are the legacy hard-band fallback.
        _grd = _amb = _soft = None
        if len(pz) and (self.gf_soft_scale > 0
                        or self.gf_ground_below is not None
                        or self.gf_label_tol > 0):
            _gi = np.clip(np.round(gx).astype(np.int64), 0, sw - 1)
            _gj = np.clip(np.round(gy).astype(np.int64), 0, sh - 1)
            _hgt = pz - gc[_gj, _gi]
            _edge = (self.gf_ground_below
                     if self.gf_ground_below is not None else 0.1)
            if self.gf_soft_scale > 0:                  # SOFT decaying target
                _exc = np.maximum(0.0, np.abs(_hgt) - _edge)
                _soft = np.exp(-(_exc / self.gf_soft_scale) ** 2
                               ).astype(np.float32)
            elif self.gf_ground_below is not None:      # hard band fallback
                _grd = _hgt <= self.gf_ground_below
                _amb = ((_hgt > self.gf_ground_below)
                        & (_hgt < self.gf_nonground_above))
            else:                                       # single threshold
                _grd = np.abs(_hgt) < self.gf_label_tol
                _amb = np.zeros(len(_hgt), bool)
        pxm = (gx * self.px).astype(np.float32)   # metre coords (crop
        pym = (gy * self.px).astype(np.float32)   # frame, BEFORE out-scale)
        _nbrF = None; _nbrM = None                # column-context buffers
        pti_c = pti[m] if pti is not None else None
        ptr_c = ptr[m] if ptr is not None else None
        _pv = None
        if prev_full is not None and len(pz):
            # nearest-pixel sample of the PREVIOUS epoch's DTM at each
            # point (source-res crop frame, same zfloor shift as pz);
            # NaN where the prior is void.  Values ride with the point
            # through augmentation, so no lockstep handling is needed.
            _pvc = prev_full[r0:r0 + sh, c0:c0 + sw] - zfloor
            _gxi = np.clip(np.round(gx).astype(np.int64), 0, sw - 1)
            _gyi = np.clip(np.round(gy).astype(np.int64), 0, sh - 1)
            _pv = _pvc[_gyi, _gxi].astype(np.float32)
        sx = self.out / sw; sy = self.out / sh
        gx = gx * sx; gy = gy * sy

        # Coverage mask at out-resolution: pixels with real point support vs
        # no-return voids. The GT (TIN) fills voids with fabricated interpolation,
        # so they must be excluded from BOTH the reconstruction loss and the RMSE.
        # Radius is a fixed ~cover_dilate_m metres regardless of crop scale.
        occ = np.zeros((self.out, self.out), bool)
        gt_dist = np.full((self.out, self.out), 1e6, np.float32)
        if len(gx) > 0:
            ix = np.clip(np.floor(gx).astype(np.int64), 0, self.out - 1)
            iy = np.clip(np.floor(gy).astype(np.int64), 0, self.out - 1)
            r_out = max(1, int(round(self.cover_dilate_m * self.out / (sw * self.px))))
            occ = coverage_from_pixels(ix, iy, self.out, self.out, r_out)
            # ground-SUPPORT distance (m): from every out-grid pixel to the
            # nearest labelled ground sample in the crop. Validation/eval use
            # it to STRATIFY error (ASPRS NVA/VVA-style; see utils/metrics.py)
            # -- pixels far from any ground measurement have TIN-interpolated
            # GT. Per-axis sampling because crops can be anisotropic.
            if self.emit_support:
                gsel = (_soft >= 0.5 if _soft is not None else
                        (_grd if _grd is not None else (pl == 0)))
                sy_m = (sh * self.px) / self.out
                sx_m = (sw * self.px) / self.out
                gt_dist = ground_support_dist(iy[gsel], ix[gsel], self.out,
                                              self.out, sy_m, sx_m)
                # EVAL-interior mask: the coverage mask dilates point
                # occupancy by cover_dilate_m so scanline gaps stay valid,
                # but at the OUTER data boundary that extends "valid" past
                # the last return -- a ribbon where the GT TIN stretches
                # hull-edge triangles and the input is nearest-filled.
                # Eroding coverage back by the same radius keeps evaluation
                # strictly inside measured data (the paper's OpenGF tiles
                # are fully covered, so this also IMPROVES comparability).
                from scipy.ndimage import distance_transform_edt as _edt
                inner = _edt(occ, sampling=(sy_m, sx_m)) >= self.cover_dilate_m
                eval_occ = occ & inner
        gt_mask = torch.from_numpy(occ.astype(np.float32))[None]   # (1,out,out)

        # subsample points to fixed N. A crop can legitimately contain no points
        # (all-water tiles, or the crop missing the data) -> zero placeholders,
        # masked out of the GF loss via pt_valid.
        if len(pz) > 0:
            rep = len(pz) < self.n_points
            sel = np.random.choice(len(pz), self.n_points, replace=rep)
            xy_pix = np.stack([gx[sel], gy[sel]], 1).astype(np.float32)
            pz_s = pz[sel].astype(np.float32)
            if self.ctx_k and self.ctx_r:
                # cylinder neighbours for column attention: nearest-first,
                # capped at k, lateral radius r, unbounded z. Tokens are
                # rotation-invariant so augmentation never touches them.
                from scipy.spatial import cKDTree
                _t = cKDTree(np.stack([pxm, pym], 1),
                             balanced_tree=False,
                             compact_nodes=False)
                _qd, _qi = _t.query(
                    np.stack([pxm[sel], pym[sel]], 1), k=self.ctx_k,
                    distance_upper_bound=self.ctx_r)
                if _qd.ndim == 1:
                    _qd = _qd[:, None]; _qi = _qi[:, None]
                _okn = np.isfinite(_qd)
                _qi = np.where(_okn, _qi, 0)
                if pti_c is not None:
                    _imc, _iqc = intensity_stats(pti_c)
                    _iN = (normalize_intensity(pti_c, _imc, _iqc)
                           .astype(np.float32))
                else:
                    _iN = np.zeros(len(pz), np.float32)
                _nN = (nreturns_features(ptr_c)[0].astype(np.float32)
                       if ptr_c is not None
                       else np.zeros(len(pz), np.float32))
                _dz = (pz[_qi] - pz_s[:, None]).astype(np.float32) / self.ctx_r
                _dl = (np.where(_okn, _qd, 0.0) / self.ctx_r).astype(np.float32)
                _nbrF = np.stack([_dl, _dz * _okn, _iN[_qi] * _okn,
                                  _nN[_qi] * _okn], -1).astype(np.float32)
                _nbrM = _okn.astype(np.float32)
            if _soft is not None:
                gtg = _soft[sel].astype(np.float32)          # SOFT in [0,1]
                valid = np.ones(self.n_points, np.float32)
            elif _grd is not None:
                gtg = _grd[sel].astype(np.float32)           # hard band
                valid = (~_amb[sel]).astype(np.float32)
            else:
                gtg = (pl[sel] == 0).astype(np.float32)
                valid = np.ones(self.n_points, np.float32)
            # the point's OWN attributes (for the per-point threshold):
            # intensity as a per-tile robust z (gain-invariant, identical
            # maths to the raster channel), returns as (n-1)/(cap-1).
            if pti_c is not None and len(pti_c) == len(pz):
                _im, _iq = intensity_stats(pti_c)
                p_int = normalize_intensity(pti_c[sel], _im, _iq)
            else:
                p_int = np.zeros(self.n_points, np.float32)
            if ptr_c is not None and len(ptr_c) == len(pz):
                p_nrt = nreturns_features(ptr_c[sel])[0].astype(np.float32)
            else:
                p_nrt = np.zeros(self.n_points, np.float32)
            if _pv is not None and len(_pv) == len(pz):
                pvd = _pv[sel].astype(np.float32)
                pvo = np.isfinite(pvd).astype(np.float32)
                pvd = np.nan_to_num(pvd, nan=0.0)
            else:
                pvd = np.zeros(self.n_points, np.float32)
                pvo = np.zeros(self.n_points, np.float32)
        else:
            xy_pix = np.zeros((self.n_points, 2), np.float32)
            pz_s = np.zeros(self.n_points, np.float32)
            gtg = np.zeros(self.n_points, np.float32)
            valid = np.zeros(self.n_points, np.float32)
            p_int = np.zeros(self.n_points, np.float32)
            p_nrt = np.zeros(self.n_points, np.float32)
            pvd = np.zeros(self.n_points, np.float32)
            pvo = np.zeros(self.n_points, np.float32)

        sample = {
            "input": x, "gt": gtt, "gt_mask": gt_mask,
            "ztop": torch.tensor(ztop, dtype=torch.float32),
            "zfloor": torch.tensor(zfloor, dtype=torch.float32),
            "xy_pix": torch.from_numpy(xy_pix),
            "pz": torch.from_numpy(pz_s),
            "gt_ground": torch.from_numpy(gtg),
            "pt_valid": torch.from_numpy(valid),
            "pt_inten": torch.from_numpy(np.ascontiguousarray(p_int)),
            "pt_nret": torch.from_numpy(np.ascontiguousarray(p_nrt)),
            "pp_prevdtm": torch.from_numpy(np.ascontiguousarray(pvd)),
            "pp_prevok": torch.from_numpy(np.ascontiguousarray(pvo)),
            "tile_id": tid,
        }
        if self.ctx_k:
            if _nbrF is None:   # no points in crop -> empty cylinders
                _nbrF = np.zeros((self.n_points, self.ctx_k, 4), np.float32)
                _nbrM = np.zeros((self.n_points, self.ctx_k), np.float32)
            sample["nbr_feat"] = torch.from_numpy(np.ascontiguousarray(_nbrF))
            sample["nbr_mask"] = torch.from_numpy(np.ascontiguousarray(_nbrM))
        if self.emit_pp:
            n0 = len(gx)
            if pti_c is not None:
                _im3, _iq3 = intensity_stats(pti_c)
                _iN3 = (normalize_intensity(pti_c, _im3, _iq3)
                        .astype(np.float32))
            else:
                _iN3 = np.zeros(n0, np.float32)
            _nN3 = (nreturns_features(ptr_c)[0].astype(np.float32)
                    if ptr_c is not None else np.zeros(n0, np.float32))
            _zn3 = (2.0 * pz / ztop - 1.0).astype(np.float32)
            if n0:
                _pxy = np.stack([gx.astype(np.float32),
                                 gy.astype(np.float32)], 1)
                _pat = np.stack([_zn3, _iN3, _nN3], 1)
            else:
                _pxy = np.zeros((0, 2), np.float32)
                _pat = np.zeros((0, 3), np.float32)
            sample["pp_xy"] = torch.from_numpy(np.ascontiguousarray(_pxy))
            sample["pp_attr"] = torch.from_numpy(np.ascontiguousarray(_pat))
            if self.emit_p2p:
                # bilinear GT sample at point coords; NaN -> masked
                _g2 = ((gtt[0].numpy() if hasattr(gtt, "numpy")
                        else np.asarray(gtt[0])) + 1.0) * ztop / 2.0
                _H2, _W2 = _g2.shape
                if n0:
                    _xf = np.clip(_pxy[:, 0], 0.0, _W2 - 1.001)
                    _yf = np.clip(_pxy[:, 1], 0.0, _H2 - 1.001)
                    _x0i = np.floor(_xf).astype(np.int64)
                    _y0i = np.floor(_yf).astype(np.int64)
                    _fx = (_xf - _x0i).astype(np.float32)
                    _fy = (_yf - _y0i).astype(np.float32)
                    _x1i = np.minimum(_x0i + 1, _W2 - 1)
                    _y1i = np.minimum(_y0i + 1, _H2 - 1)
                    _gv = ((1 - _fx) * (1 - _fy) * _g2[_y0i, _x0i]
                           + _fx * (1 - _fy) * _g2[_y0i, _x1i]
                           + (1 - _fx) * _fy * _g2[_y1i, _x0i]
                           + _fx * _fy * _g2[_y1i, _x1i])
                    _dz = (pz - _gv).astype(np.float32)
                    _dzm = np.isfinite(_dz).astype(np.float32)
                    _dz = np.nan_to_num(_dz, nan=0.0,
                                        posinf=0.0, neginf=0.0)
                else:
                    _dz = np.zeros(0, np.float32)
                    _dzm = np.zeros(0, np.float32)
                sample["pp_dz"] = torch.from_numpy(_dz)
                sample["pp_dzm"] = torch.from_numpy(_dzm)
        if self.emit_support:
            sample["gt_dist"] = torch.from_numpy(gt_dist)[None]
            if len(gx) == 0:
                eval_occ = occ
            sample["eval_mask"] = torch.from_numpy(
                eval_occ.astype(np.float32))[None]
        if self.augment:
            sample = _augment(sample, self.out)
        sample["depth"] = sample["input"][:1].clone()   # depth channel, for viz
        return sample


def _norm(t, ztop):
    return (2.0 * t / ztop - 1.0)


def _fill_nan_nearest(a):
    """Replace NaN cells with the value of the nearest finite cell so a void DEM
    region becomes a coherent finite surface (never NaN). This keeps NaN out of
    the bilinear resize (which would spread it) and out of the discriminator
    (where one NaN patch corrupts every weight in a single step). The separate
    point-coverage gt_mask still excludes these pixels from the loss/RMSE, so the
    fill value never affects the optimisation -- it only prevents NaN poisoning.
    An all-NaN tile (no finite reference) falls back to zeros."""
    m = np.isnan(a)
    if not m.any():
        return a
    if m.all():
        return np.zeros_like(a)
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(m, return_distances=False, return_indices=True)
    return a[tuple(idx)]


_CG_MAX = None


def _cgroup_pressure():
    """cgroup-v2 memory current/max; 0.0 when unknown/unlimited."""
    global _CG_MAX
    try:
        if _CG_MAX is None:
            m = Path("/sys/fs/cgroup/memory.max").read_text().strip()
            _CG_MAX = float("inf") if m == "max" else float(m)
        if not np.isfinite(_CG_MAX):
            return 0.0
        return (float(Path("/sys/fs/cgroup/memory.current").read_text())
                / _CG_MAX)
    except Exception:
        return 0.0


def _drop_cache(paths):
    """posix_fadvise(DONTNEED): release these files' page-cache pages.

    Why: streaming 85k tiles charges the cgroup's page cache; the kernel
    reclaims it under pressure, but reclaim at memory.max is synchronous --
    an allocation burst there gets a worker OOM-killed even with 100 GB of
    reclaimable cache (observed repeatedly: anon flat ~6 G, file ~90-113 G,
    occasional kill). Shedding our own cold pages keeps usage away from the
    wall without relying on cgroup write permissions."""
    for q in paths:
        try:
            fd = os.open(str(q), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass


def _augment(s, out):
    # random 90-deg rotation + flips (paper). Radiometry is now IMAGE CHANNELS
    # in s["input"], so it is transformed together with depth/GT/mask -- the whole
    # (C,H,W) tensor and the point coords move consistently.
    has_mask = "gt_mask" in s
    k = int(np.random.randint(4))
    if k:
        s["input"] = torch.rot90(s["input"], k, dims=(-2, -1))
        s["gt"] = torch.rot90(s["gt"], k, dims=(-2, -1))
        if has_mask:
            s["gt_mask"] = torch.rot90(s["gt_mask"], k, dims=(-2, -1))
        if "gt_dist" in s:
            s["gt_dist"] = torch.rot90(s["gt_dist"], k, dims=(-2, -1))
        x = s["xy_pix"][:, 0].clone(); y = s["xy_pix"][:, 1].clone()
        m = out - 1
        for _ in range(k):                              # rotate points 90 deg CCW
            x, y = y, (m - x)
        s["xy_pix"][:, 0] = x; s["xy_pix"][:, 1] = y
        if "pp_xy" in s:
            px_ = s["pp_xy"][:, 0].clone(); py_ = s["pp_xy"][:, 1].clone()
            for _ in range(k):
                px_, py_ = py_, (m - px_)
            s["pp_xy"][:, 0] = px_; s["pp_xy"][:, 1] = py_
    if np.random.rand() < 0.5:                          # horizontal flip
        s["input"] = torch.flip(s["input"], [-1])
        s["gt"] = torch.flip(s["gt"], [-1])
        if has_mask:
            s["gt_mask"] = torch.flip(s["gt_mask"], [-1])
        if "gt_dist" in s:
            s["gt_dist"] = torch.flip(s["gt_dist"], [-1])
        s["xy_pix"][:, 0] = (out - 1) - s["xy_pix"][:, 0]
        if "pp_xy" in s:
            s["pp_xy"][:, 0] = (out - 1) - s["pp_xy"][:, 0]
    if np.random.rand() < 0.5:                          # vertical flip
        s["input"] = torch.flip(s["input"], [-2])
        s["gt"] = torch.flip(s["gt"], [-2])
        if has_mask:
            s["gt_mask"] = torch.flip(s["gt_mask"], [-2])
        if "gt_dist" in s:
            s["gt_dist"] = torch.flip(s["gt_dist"], [-2])
        s["xy_pix"][:, 1] = (out - 1) - s["xy_pix"][:, 1]
        if "pp_xy" in s:
            s["pp_xy"][:, 1] = (out - 1) - s["pp_xy"][:, 1]
    return s


def pp_collate(batch):
    """default_collate, except variable-length pillar points are
    concatenated FLAT with a per-sample batch index (dynamic voxelization,
    MVF Zhou et al. 2020; CHANGES #49). Samples without pillar keys pass
    through default_collate untouched."""
    from torch.utils.data import default_collate
    if "pp_xy" not in batch[0]:
        return default_collate(batch)
    xs = [s.pop("pp_xy") for s in batch]
    at = [s.pop("pp_attr") for s in batch]
    dz = [s.pop("pp_dz", None) for s in batch]
    dm = [s.pop("pp_dzm", None) for s in batch]
    out = default_collate(batch)
    out["pp_xy"] = torch.cat(xs, 0)
    out["pp_attr"] = torch.cat(at, 0)
    out["pp_bidx"] = torch.cat(
        [torch.full((x.shape[0],), i, dtype=torch.long)
         for i, x in enumerate(xs)])
    if dz[0] is not None:
        out["pp_dz"] = torch.cat(dz, 0)
        out["pp_dzm"] = torch.cat(dm, 0)
    return out
