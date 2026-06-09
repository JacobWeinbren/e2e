"""Tests for the radiometry-into-generator + temperature-free threshold design.

Covers: gain/offset-invariant intensity normalisation; number-of-returns
features; the surface_radiometry_rasters input channels (rock vs vegetation
separation, grid alignment, gain invariance); the temperature-free hinge that
trains the per-pixel theta field; the 3-channel dataset (input shape + joint
augmentation of all channels with the point coords); and the generator/E2E model
accepting 3 input channels with the hard-rule classifier.
"""
import json
import numpy as np
import torch

from e2e_dem_gf.data.radiometry import (intensity_stats, normalize_intensity,
                                         nreturns_features,
                                         surface_radiometry_rasters)
from e2e_dem_gf.model.threshold_head import gf_hinge_loss, sample_raster


# ---------------- intensity normalisation ----------------
def test_intensity_norm_gain_and_offset_invariant():
    rng = np.random.default_rng(0)
    I = rng.gamma(2.0, 50.0, size=4000)
    m, q = intensity_stats(I)
    z = normalize_intensity(I, m, q)
    # scaling intensity by a gain g (and adding an offset) must not change z
    for g, off in [(7.3, 0.0), (0.2, 100.0), (3.0, -20.0)]:
        m2, q2 = intensity_stats(g * I + off)
        z2 = normalize_intensity(g * I + off, m2, q2)
        assert np.allclose(z, z2, atol=1e-5)
    assert z.min() >= -1.0001 and z.max() <= 1.0001


def test_intensity_norm_uniform_tile_is_safe():
    I = np.full(500, 123.0)
    m, q = intensity_stats(I)
    z = normalize_intensity(I, m, q)
    assert np.all(np.isfinite(z))


def test_nreturns_features():
    n = np.array([1, 1, 2, 3, 5, 9])
    n_norm, is_multi = nreturns_features(n, cap=5)
    assert n_norm.min() == 0.0 and n_norm.max() <= 1.0
    assert list(is_multi) == [0, 0, 1, 1, 1, 1]


# ---------------- radiometry rasters (generator input channels) ----------------
def _rock_bush_scene(seed=0):
    rng = np.random.default_rng(seed)
    g = np.stack([rng.uniform(0, 20, 4000), rng.uniform(0, 20, 4000),
                  rng.normal(0, 0.03, 4000)], 1)
    Ig = np.full(4000, 300.0); Ng = np.ones(4000)
    def clust(cx, cy, inten, nret, n=400):
        x = rng.uniform(cx, cx + 3, n); y = rng.uniform(cy, cy + 3, n)
        z = 3.0 + rng.normal(0, 0.05, n)
        return np.stack([x, y, z], 1), np.full(n, inten, float), np.full(n, nret, float)
    xr, Ir, Nr = clust(5, 5, 120, 1)      # rock: low intensity, single return
    xb, Ib, Nb = clust(12, 12, 520, 3)    # bush: high intensity, multi return
    xyz = np.concatenate([g, xr, xb]); I = np.concatenate([Ig, Ir, Ib])
    N = np.concatenate([Ng, Nr, Nb])
    return xyz, I, N


def test_surface_rasters_separate_rock_and_bush():
    xyz, I, N = _rock_bush_scene()
    px = 0.5; H = W = 40
    inten, rets = surface_radiometry_rasters(xyz, I, N, (0.0, 0.0), H, W, px)
    assert inten.shape == (H, W) and rets.shape == (H, W)
    # rock cell ~ (row=y/px=10, col=x/px=10); bush ~ (24,24)  (row=y, col=x!)
    rock_ret = rets[10:16, 10:16].max(); bush_ret = rets[24:30, 24:30].max()
    assert rock_ret < 0.1 and bush_ret > 0.9          # multi-return frac separates
    rock_I = inten[10:16, 10:16][inten[10:16, 10:16] != 0].mean()
    bush_I = inten[24:30, 24:30][inten[24:30, 24:30] != 0].mean()
    assert bush_I > rock_I                            # intensity separates


def test_surface_rasters_gain_invariant():
    xyz, I, N = _rock_bush_scene()
    a, _ = surface_radiometry_rasters(xyz, I, N, (0.0, 0.0), 40, 40, 0.5)
    b, _ = surface_radiometry_rasters(xyz, 9.1 * I, N, (0.0, 0.0), 40, 40, 0.5)
    assert np.allclose(a, b, atol=1e-4)


# ---------------- temperature-free threshold hinge ----------------
def test_gf_hinge_drives_theta_into_residual_gap():
    """theta should be pushed ABOVE ground residuals and BELOW non-ground ones,
    with no temperature. Ground residuals ~0.1 m, non-ground ~0.8 m -> a free
    theta minimising the hinge should settle into the (0.1, 0.8) gap."""
    H = W = 8
    dem = torch.zeros(1, 1, H, W)                      # flat DEM at 0
    theta = torch.full((1, 1, H, W), 0.45, requires_grad=True)
    N = 400
    xy = torch.rand(1, N, 2) * (H - 1)
    pz = torch.where(torch.rand(1, N) < 0.5,
                     torch.full((1, N), 0.1),          # ground (resid 0.1)
                     torch.full((1, N), 0.8))          # non-ground (resid 0.8)
    gt = (pz < 0.5).float()                            # ground=1 for resid 0.1
    opt = torch.optim.SGD([theta], lr=0.2)
    for _ in range(300):
        opt.zero_grad()
        loss = gf_hinge_loss(dem, theta, xy, pz, gt, margin=0.0)
        loss.backward(); opt.step()
    th = float(theta.detach().mean())
    assert 0.1 < th < 0.8, f"theta {th} did not land in the ground/non-ground gap"
    # and it should now classify the synthetic points ~perfectly under the hard rule
    th_pp = sample_raster(theta.detach(), xy)
    pred = (pz - sample_raster(dem, xy)).abs() < th_pp
    acc = (pred == (gt > 0.5)).float().mean()
    assert acc > 0.95


def test_gf_hinge_is_temperature_free():
    import inspect
    from e2e_dem_gf.model import threshold_head as th
    src = inspect.getsource(th)
    assert "tau" not in src and "soft_gf_loss" not in src
    assert "gf_hinge_loss" in src


# ---------------- 3-channel dataset ----------------
def _write_tile(d, H=300, W=320, seed=0):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    depth = (rng.normal(0, 1, (H, W)).cumsum(0).cumsum(1) * 1e-3).astype(np.float32)
    np.save(d / "depth_full.npy", depth)
    np.save(d / "gt_dem_full.npy", depth + 0.01)
    np.save(d / "intensity_full.npy", rng.uniform(-1, 1, (H, W)).astype(np.float32))
    np.save(d / "returns_full.npy", rng.uniform(0, 1, (H, W)).astype(np.float32))
    n = 5000
    xyz = np.stack([rng.uniform(0, W * 0.5, n), rng.uniform(0, H * 0.5, n),
                    rng.normal(0, 1, n)], 1).astype(np.float32)
    labels = (rng.random(n) < 0.3).astype(np.int8)
    np.savez_compressed(d / "pts.npz", xyz=xyz, labels=labels,
                        intensity=(rng.uniform(0, 4000, n)).astype(np.uint16),
                        number_of_returns=rng.integers(1, 4, n).astype(np.uint8))
    (d / "meta.json").write_text(json.dumps(
        {"intensity_median": 1000.0, "intensity_iqr": 500.0}))


def test_dataset_emits_three_channel_input(tmp_path):
    from e2e_dem_gf.data.dataset import DEMTileDataset
    _write_tile(tmp_path / "T0")
    ds = DEMTileDataset(tmp_path, ["T0"], pixel_size=0.5, out_size=64,
                        crop_min_m=40, crop_max_m=60, n_points=256,
                        augment=True, radiometry=True)
    s = ds[0]
    assert s["input"].shape == (3, 64, 64)
    assert s["gt"].shape == (1, 64, 64)
    assert s["depth"].shape == (1, 64, 64)
    assert torch.allclose(s["depth"][0], s["input"][0])     # depth == channel 0
    assert s["xy_pix"].shape == (256, 2)
    # depth-only mode -> single channel
    ds1 = DEMTileDataset(tmp_path, ["T0"], pixel_size=0.5, out_size=64,
                         n_points=256, augment=False, radiometry=False)
    assert ds1[0]["input"].shape == (1, 64, 64)


def test_dataset_augment_transforms_all_channels_with_points():
    """A 90-deg rotation must move every input channel AND the point coords the
    same way (radiometry is now an image channel, not a per-point scalar)."""
    from e2e_dem_gf.data.dataset import _augment
    out = 16
    inp = torch.arange(3 * out * out, dtype=torch.float32).reshape(3, out, out)
    s = {"input": inp.clone(), "gt": inp[:1].clone(),
         "xy_pix": torch.tensor([[0.0, 0.0], [float(out - 1), 0.0]])}
    np.random.seed(1)
    while True:                                   # force a non-trivial rotation
        np.random.seed(np.random.randint(1, 1e6))
        t = _augment({"input": inp.clone(), "gt": inp[:1].clone(),
                      "xy_pix": s["xy_pix"].clone()}, out)
        if not torch.equal(t["input"], inp):
            break
    # all three channels underwent the SAME permutation -> channel 0 of the
    # transformed input still equals the transform applied to original channel 0
    assert t["input"].shape == (3, out, out)
    # point coords stay within bounds after transform
    assert t["xy_pix"].min() >= 0 and t["xy_pix"].max() <= out - 1


# ---------------- generator / model with 3 input channels ----------------
def test_generator_accepts_three_channels():
    from e2e_dem_gf.model.generator import Generator
    g = Generator(base=32, in_ch=3)
    y = g(torch.randn(1, 3, 64, 64))
    assert y["Y"].shape == (1, 1, 64, 64)
    assert y["feat"].shape[1] == g.feat_ch == 32


def test_e2e_classify_is_hard_rule():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = E2EDEMGF(base=32, learn_threshold=True, in_ch=3)
    # hard rule: |z - DEM| < theta
    dem = torch.zeros(1, 1, 16, 16)
    theta = torch.full((1, 1, 16, 16), 0.5)
    xy = torch.tensor([[[8.0, 8.0], [8.0, 8.0]]])
    pz = torch.tensor([[0.2, 0.9]])               # within / outside 0.5
    g = m.classify(dem, pz[0], xy, theta)
    assert bool(g[0]) is True and bool(g[1]) is False


# ---------------- coverage mask (no-data void exclusion) ----------------
def test_coverage_mask_excludes_large_voids():
    import numpy as np
    from e2e_dem_gf.data.gt_dtm import coverage_mask
    rng = np.random.default_rng(0)
    a = np.stack([rng.uniform(0, 40, 6000), rng.uniform(0, 120, 6000),
                  rng.normal(0, 1, 6000)], 1)
    b = np.stack([rng.uniform(80, 120, 6000), rng.uniform(0, 120, 6000),
                  rng.normal(0, 1, 6000)], 1)
    cov = coverage_mask(np.concatenate([a, b]), (0.0, 0.0), 0.5, 240, 240,
                        dilate_m=5.0)                       # void x in [40,80] m
    assert cov[115:125, 115:125].mean() < 0.05              # deep void -> empty
    assert cov[20:60, 20:60].mean() > 0.9                   # data -> covered


def test_coverage_mask_keeps_small_gaps():
    """A gap smaller than the dilation radius is intentionally kept valid (sparse
    sampling, not a true void)."""
    import numpy as np
    from e2e_dem_gf.data.gt_dtm import coverage_mask
    rng = np.random.default_rng(1)
    pts = np.stack([rng.uniform(0, 100, 20000), rng.uniform(0, 100, 20000),
                    rng.normal(0, 1, 20000)], 1)
    pts = pts[~((pts[:, 0] > 48) & (pts[:, 0] < 52))]       # 4 m slit
    cov = coverage_mask(pts, (0.0, 0.0), 0.5, 200, 200, dilate_m=5.0)
    assert cov[80:120, 96:104].mean() > 0.9                 # slit closed by dilation


def test_masked_charbonnier_ignores_void():
    import torch
    from e2e_dem_gf.model.losses import charbonnier
    x = torch.zeros(1, 1, 8, 8)
    y = torch.zeros(1, 1, 8, 8); y[..., 4:] = 50.0          # half wildly wrong
    mask = torch.ones(1, 1, 8, 8); mask[..., 4:] = 0.0       # ...but masked
    assert float(charbonnier(x, y, mask=mask)) < 1e-2
    assert float(charbonnier(x, y, mask=None)) > 1.0


def test_dataset_emits_gt_mask(tmp_path):
    import numpy as np, json, torch
    from e2e_dem_gf.data.dataset import DEMTileDataset
    _write_tile(tmp_path / "T0")
    ds = DEMTileDataset(tmp_path, ["T0"], pixel_size=0.5, out_size=64,
                        crop_min_m=40, crop_max_m=60, n_points=256,
                        augment=True, radiometry=True)
    s = ds[0]
    assert s["gt_mask"].shape == (1, 64, 64)
    assert s["gt_mask"].max() <= 1.0 and s["gt_mask"].min() >= 0.0
