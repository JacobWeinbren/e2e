"""Fast self-checks. The numpy parts (projection, scene representation) run
anywhere; the torch model shape/backward checks run where torch is installed
(e.g. your GPU box)."""
import sys, numpy as np
sys.path.insert(0, ".")


def test_projection():
    from e2e_dem_gf.model.projection import depth_map_numpy, normalise, ProjectionConfig
    rng = np.random.default_rng(0)
    g = np.c_[rng.uniform(0, 40, 20000), rng.uniform(0, 40, 20000),
              10 + 0.05 * rng.uniform(0, 40, 20000)]
    d, ztop, org, zfloor = depth_map_numpy(g, ProjectionConfig(pixel_size=0.5, rho=6))
    assert np.isnan(d).sum() == 0 and d.ndim == 2
    nm = normalise(d, ztop); assert -1.01 <= nm.min() and nm.max() <= 1.01
    print(f"[ok] projection: grid {d.shape}, no NaNs, normalised OK")


def test_scene_repr():
    from e2e_dem_gf.scene.representation import build, CHANNELS
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 200, 30000); y = rng.uniform(0, 200, 30000)
    xyz = np.c_[x, y, 50 + 0.3 * x + rng.normal(0, 0.3, 30000)]
    r = build(xyz, np.ones(len(xyz), bool), size=96, n_views=3)
    assert r.shape == (3, len(CHANNELS), 96, 96) and np.isnan(r).sum() == 0
    print(f"[ok] scene representation: {r.shape}, channels={CHANNELS}")


def test_model():
    try:
        import torch
    except Exception:
        print("[skip] torch not installed - run on the GPU box"); return
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    from e2e_dem_gf.model import losses as L
    from e2e_dem_gf.model.threshold_head import gf_hinge_loss, tv_loss
    from e2e_dem_gf.scene.model import TLFNet
    m = E2EDEMGF(base=16, learn_threshold=True)
    depth = torch.randn(2, 1, 128, 128)
    out = m.gen(depth); theta = m.thresh(out["feat"])
    assert out["Y"].shape == (2, 1, 128, 128)
    assert out["Yc1"].shape[-1] == 8 and out["Yc2"].shape[-1] == 16
    assert theta.shape == (2, 1, 128, 128)
    gt = torch.randn(2, 1, 128, 128).clamp(-1, 1)
    rec = L.multiscale_recon(out, gt)
    xy = torch.rand(2, 256, 2) * 127; pz = torch.randn(2, 256) * 5
    gg = (torch.rand(2, 256) > 0.5).float()
    dem_m = (out["Y"] + 1) * 10 / 2
    gf = gf_hinge_loss(dem_m, theta, xy, pz, gg) + 0.05 * tv_loss(theta)
    (rec + gf).backward()
    d = m.disc(gt); assert d.dim() == 4
    # scene classifier forward
    scn = TLFNet(in_ch=5, num_classes=4, n_views=3)
    logit, _ = scn(torch.randn(2, 3, 5, 96, 96)); assert logit.shape == (2, 4)
    print(f"[ok] model: GF shapes + backward OK; disc {tuple(d.shape)}; "
          f"TLFNet logits {tuple(logit.shape)}")


if __name__ == "__main__":
    test_projection(); test_scene_repr(); test_model(); print("SMOKE TEST DONE")
