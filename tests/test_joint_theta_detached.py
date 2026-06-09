import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2e_dem_gf.model.threshold_head import (ThresholdHead, gf_hinge_loss,
                                             tv_loss)


def _toy(B=2, C=8, H=16, W=16, N=64):
    torch.manual_seed(0)
    trunk = torch.nn.Conv2d(3, C, 3, padding=1)
    x = torch.randn(B, 3, H, W)
    feat = trunk(x)
    dem = feat.mean(1, keepdim=True)
    xy = torch.rand(B, N, 2) * (W - 1)
    pz = torch.randn(B, N)
    gg = (torch.rand(B, N) > 0.5).float()
    pv = torch.ones(B, N)
    return trunk, feat, dem, xy, pz, gg, pv


def test_detached_probe_sends_no_gradient_to_trunk():
    trunk, feat, dem, xy, pz, gg, pv = _toy()
    head = ThresholdHead(c_in=feat.shape[1])
    theta = head(feat.detach())
    loss = gf_hinge_loss(dem.detach(), theta, xy, pz, gg, weight=pv) \
        + 0.05 * tv_loss(theta)
    loss.backward()
    assert all(p.grad is None for p in trunk.parameters())
    hg = [p.grad for p in head.parameters() if p.grad is not None]
    assert hg and all(torch.isfinite(g).all() for g in hg)


def test_head_learns_to_separate():
    torch.manual_seed(0)
    B, C, H, W, N = 1, 4, 16, 16, 256
    feat = torch.randn(B, C, H, W)
    dem = torch.zeros(B, 1, H, W)
    xy = torch.rand(B, N, 2) * (W - 1)
    # ground points 0.1 m off the DEM, non-ground 0.8 m off:
    gg = (torch.rand(B, N) > 0.5).float()
    pz = torch.where(gg > 0.5, torch.full((B, N), 0.1),
                     torch.full((B, N), 0.8))
    head = ThresholdHead(c_in=C)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        theta = head(feat)
        loss = gf_hinge_loss(dem, theta, xy, pz, gg) + 0.05 * tv_loss(theta)
        if first is None:
            first = float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
    assert float(loss) < first  # hinge decreases
    th = head(feat)
    assert 0.1 < float(th.median()) < 0.8  # theta lands between the classes


def test_unbounded_head_exceeds_old_ceiling_and_respects_floor():
    torch.manual_seed(0)
    head = ThresholdHead(c_in=4, theta_min=0.1, theta_max=None)
    feat = torch.randn(2, 4, 8, 8) * 50.0   # strong drive
    th = head(feat)
    assert torch.isfinite(th).all()
    assert float(th.min()) >= 0.1 - 1e-6    # floor holds
    assert float(th.max()) > 0.9            # ceiling gone


def test_extra_radiometry_route_is_live():
    torch.manual_seed(0)
    head = ThresholdHead(c_in=4, theta_min=0.1, theta_max=None, extra_ch=2)
    feat = torch.randn(1, 4, 16, 16)
    extra = torch.randn(1, 2, 16, 16)
    t1 = head(feat, extra=extra)
    t2 = head(feat, extra=extra + 1.0)
    assert t1.shape == (1, 1, 16, 16) and torch.isfinite(t1).all()
    assert not torch.allclose(t1, t2)       # the extra input changes theta
    assert float(t1.min()) >= 0.1 - 1e-6    # floor still holds


def test_model_routes_radiometry_when_flagged():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = E2EDEMGF(base=32, learn_threshold=True, theta_min=0.1,
                 theta_max=None, in_ch=3, theta_extra_radiometry=True)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        th1 = m(x)["theta"]
        x2 = x.clone(); x2[:, 1] += 1.0     # perturb intensity only
        th2 = m(x2)["theta"]
    assert not torch.allclose(th1, th2)     # theta sees intensity directly


def test_point_head_separates_colocated_populations():
    """THE capability test: two populations at the SAME xy and the SAME
    |residual| (1.0 m), differing only in the point's own intensity.
    Ground-labelled bright (rock) vs non-ground dim (gorse). A raster theta
    is constant across them by construction; the point head must learn
    theta_i above 1.0 for one and below 1.0 for the other."""
    from e2e_dem_gf.model.threshold_head import (PointThresholdHead,
                                                 gf_hinge_from_resid)
    torch.manual_seed(0)
    head = PointThresholdHead(theta_min=0.1)
    N = 256
    base = torch.zeros(1, N, 6)
    base[..., 0] = 0.6                      # same field prior
    v = base.clone()
    v[0, :N // 2, 4] = 0.8                  # bright -> labelled ground
    v[0, N // 2:, 4] = -0.5                 # dim    -> labelled non-ground
    gg = torch.zeros(1, N); gg[0, :N // 2] = 1.0
    absr = torch.full((1, N), 1.0)
    opt = torch.optim.Adam(head.parameters(), lr=5e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = gf_hinge_from_resid(absr, head(v), gg)
        loss.backward(); opt.step()
    th = head(v).detach()
    assert float(th[0, :N // 2].min()) > 1.0    # rock recovered
    assert float(th[0, N // 2:].max()) < 1.0    # gorse excluded


def test_point_loss_is_detached_from_generator_and_field():
    from e2e_dem_gf.model.threshold_head import (PointThresholdHead,
                                                 ThresholdHead,
                                                 point_theta_inputs,
                                                 gf_hinge_from_resid)
    torch.manual_seed(0)
    trunk = torch.nn.Conv2d(3, 1, 3, padding=1)     # stand-in generator
    field = ThresholdHead(c_in=3, theta_max=None)
    phead = PointThresholdHead()
    x = torch.randn(1, 3, 32, 32)
    dem = trunk(x)
    thf = field(x)
    xy = torch.rand(1, 64, 2) * 31
    pz = torch.randn(1, 64)
    v, absr = point_theta_inputs(dem.detach(), thf.detach(),
                                 x.detach(), xy, pz,
                                 torch.randn(1, 64), torch.rand(1, 64))
    loss = gf_hinge_from_resid(absr, phead(v), torch.ones(1, 64))
    loss.backward()
    assert trunk.weight.grad is None                 # generator untouched
    assert all(p.grad is None for p in field.parameters())  # field untouched
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in phead.parameters())          # point head trains


def test_model_builds_point_head_and_inputs_shape():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    from e2e_dem_gf.model.threshold_head import point_theta_inputs
    m = E2EDEMGF(base=32, learn_threshold=True, theta_min=0.1,
                 theta_max=None, in_ch=3, theta_extra_radiometry=True,
                 point_theta=True)
    assert hasattr(m, "point_head") and m.point_theta
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = m(x)
        v, absr = point_theta_inputs(out["Y"], out["theta"], x,
                                     torch.rand(1, 32, 2) * 63,
                                     torch.randn(1, 32),
                                     torch.randn(1, 32), torch.rand(1, 32))
        th = m.point_head(v)
    assert v.shape == (1, 32, 6) and th.shape == (1, 32)
    assert float(th.min()) >= 0.1 - 1e-6


def test_dataset_emits_per_point_attrs(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset
    d = tmp_path / "tileA"; d.mkdir()
    H = W = 64
    np.save(d / "depth_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "gt_dem_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "intensity_full.npy", np.zeros((H, W), np.float32))
    np.save(d / "returns_full.npy", np.zeros((H, W), np.float32))
    n = 300
    xyz = np.column_stack([np.random.rand(n) * W * 0.5,
                           np.random.rand(n) * H * 0.5,
                           np.random.rand(n)])
    np.savez(d / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n).astype(np.int64),
             intensity=np.random.randint(0, 4000, n).astype(np.float32),
             number_of_returns=np.random.randint(1, 6, n))
    ds = DEMTileDataset(str(tmp_path), ["tileA"], pixel_size=0.5,
                        out_size=32, n_points=128, emit_support=False,
                        augment=False, drop_page_cache="never",
                        radiometry=True)
    s = ds[0]
    assert s["pt_inten"].shape == (128,) and s["pt_nret"].shape == (128,)
    assert float(s["pt_inten"].abs().max()) <= 1.0 + 1e-6   # robust-z scaled
    assert 0.0 <= float(s["pt_nret"].min()) <= float(s["pt_nret"].max()) <= 1.0
    assert float(s["pt_inten"].std()) > 0                    # carries signal
    # old-cache fallback: no per-point attrs -> zeros, still functional
    d2 = tmp_path / "tileB"; d2.mkdir()
    for f in ("depth_full.npy", "gt_dem_full.npy",
              "intensity_full.npy", "returns_full.npy"):
        np.save(d2 / f, np.random.rand(H, W).astype(np.float32))
    np.savez(d2 / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n).astype(np.int64))
    ds2 = DEMTileDataset(str(tmp_path), ["tileB"], pixel_size=0.5,
                         out_size=32, n_points=128, emit_support=False,
                         augment=False, drop_page_cache="never",
                         radiometry=True)
    s2 = ds2[0]
    assert float(s2["pt_inten"].abs().sum()) == 0.0
    assert float(s2["pt_nret"].abs().sum()) == 0.0


def test_point_head_is_identity_on_field_at_init():
    """Untrained head == the field prior exactly (zero last layer +
    residual-on-prior), so epoch-1 classification matches the field rule."""
    from e2e_dem_gf.model.threshold_head import PointThresholdHead
    torch.manual_seed(0)
    head = PointThresholdHead(theta_min=0.1)
    v = torch.randn(2, 128, 6)
    v[..., 0] = 0.1 + torch.rand(2, 128) * 2.9     # field in (0.1, 3.0)
    th = head(v)
    assert torch.allclose(th, v[..., 0], atol=1e-5)
    # and inside the full model (no outer re-init may break it)
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = E2EDEMGF(base=32, learn_threshold=True, theta_min=0.1,
                 theta_max=None, in_ch=3, theta_extra_radiometry=True,
                 point_theta=True)
    th2 = m.point_head(v)
    assert torch.allclose(th2, v[..., 0], atol=1e-5)


def test_point_head_context_is_identity_at_init_and_ablates_cleanly():
    """Zero-init h => WITH random context the head still equals the field
    prior at init; nbr=None and use_context=False are the same (architecture-
    ablated) path; an all-masked cylinder is finite and also identity."""
    from e2e_dem_gf.model.threshold_head import PointThresholdHead
    torch.manual_seed(0)
    head = PointThresholdHead(theta_min=0.1, context=True)
    v = torch.randn(2, 64, 6)
    v[..., 0] = 0.1 + torch.rand(2, 64) * 2.9
    nbr = torch.randn(2, 64, 8, 4)
    msk = torch.ones(2, 64, 8)
    th_ctx = head(v, nbr=nbr, nbr_mask=msk)
    th_off = head(v, nbr=nbr, nbr_mask=msk, use_context=False)
    th_non = head(v)
    th_emp = head(v, nbr=nbr, nbr_mask=torch.zeros(2, 64, 8))
    for th in (th_ctx, th_off, th_non, th_emp):
        assert torch.isfinite(th).all()
        assert torch.allclose(th, v[..., 0], atol=1e-5)
    assert torch.allclose(th_off, th_non)


def test_column_attention_separates_identical_v_by_context_only():
    """Two returns with IDENTICAL v but different cylinders (connected ramp
    vs empty/suspended) become separable -- decision changed by context
    alone, which no v-only head can do."""
    from e2e_dem_gf.model.threshold_head import (PointThresholdHead,
                                                 gf_hinge_from_resid)
    torch.manual_seed(1)
    head = PointThresholdHead(theta_min=0.1, context=True)
    K = 8
    v = torch.zeros(1, 2, 6); v[..., 0] = 1.0           # same field prior
    nbr = torch.zeros(1, 2, K, 4)
    dl = torch.linspace(0.1, 1.0, K)
    nbr[0, 0, :, 0] = dl                                 # connected: ramp of
    nbr[0, 0, :, 1] = -dl                                # returns descending
    msk = torch.zeros(1, 2, K); msk[0, 0] = 1.0          # suspended: empty
    absres = torch.full((1, 2), 2.0)
    gg = torch.tensor([[1.0, 0.0]])                      # ground / non-ground
    th0 = head(v, nbr=nbr, nbr_mask=msk)
    assert torch.allclose(th0[0, 0], th0[0, 1], atol=1e-5)   # init: identical
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        loss = gf_hinge_from_resid(absres, head(v, nbr=nbr, nbr_mask=msk),
                                   gg, margin=0.1)
        loss.backward(); opt.step()
    th = head(v, nbr=nbr, nbr_mask=msk)
    assert float(th[0, 0]) > 2.0 > float(th[0, 1])
    # and the no-context path CANNOT separate them (identical v)
    tn = head(v, use_context=False)
    assert torch.allclose(tn[0, 0], tn[0, 1], atol=1e-5)


def test_dataset_emits_column_context(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset
    d = tmp_path / "tileA"; d.mkdir()
    H = W = 64
    np.save(d / "depth_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "gt_dem_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "intensity_full.npy", np.zeros((H, W), np.float32))
    np.save(d / "returns_full.npy", np.zeros((H, W), np.float32))
    n = 300
    xyz = np.column_stack([np.random.rand(n) * W * 0.5,
                           np.random.rand(n) * H * 0.5,
                           np.random.rand(n) * 4.0])
    np.savez(d / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n).astype(np.int64),
             intensity=np.random.randint(0, 4000, n).astype(np.float32),
             number_of_returns=np.random.randint(1, 6, n))
    ds = DEMTileDataset(str(tmp_path), ["tileA"], pixel_size=0.5,
                        out_size=32, n_points=128, emit_support=False,
                        augment=False, drop_page_cache="never",
                        radiometry=True,
                        point_context_radius_m=5.0, point_context_k=8)
    s = ds[0]
    assert s["nbr_feat"].shape == (128, 8, 4)
    assert s["nbr_mask"].shape == (128, 8)
    mk = s["nbr_mask"].numpy(); nf = s["nbr_feat"].numpy()
    assert set(np.unique(mk)).issubset({0.0, 1.0})
    assert mk.sum() > 0                       # dense fixture has neighbours
    assert float(np.abs(nf[..., 0]).max()) <= 1.0 + 1e-5      # d_lat/r <= 1
    assert float(np.abs(nf[..., 1]).max()) <= 4.0 / 5.0 + 1e-5  # |dz|/r bound
    # old cache (no per-point attrs): geometry channels still populated
    d2 = tmp_path / "tileB"; d2.mkdir()
    for f in ("depth_full.npy", "gt_dem_full.npy",
              "intensity_full.npy", "returns_full.npy"):
        np.save(d2 / f, np.random.rand(H, W).astype(np.float32))
    np.savez(d2 / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n).astype(np.int64))
    ds2 = DEMTileDataset(str(tmp_path), ["tileB"], pixel_size=0.5,
                         out_size=32, n_points=128, emit_support=False,
                         augment=False, drop_page_cache="never",
                         radiometry=True,
                         point_context_radius_m=5.0, point_context_k=8)
    s2 = ds2[0]
    assert s2["nbr_mask"].sum() > 0
    assert float(s2["nbr_feat"][..., 2].abs().sum()) == 0.0   # inten zeros


def test_pillar_encoder_shapes_empty_and_grad():
    """Dynamic voxelization: flattened points + batch index, no cap, no
    padding; empty pillars exactly zero; gradients reach the MLP."""
    from e2e_dem_gf.model.pillar_encoder import PillarEncoder
    torch.manual_seed(0)
    enc = PillarEncoder(out_ch=16)
    B, H, W = 2, 32, 32
    n0, n1 = 400, 150
    xy = torch.cat([torch.rand(n0, 2) * 16.0, torch.rand(n1, 2) * 16.0])
    attr = torch.randn(n0 + n1, 3)
    bidx = torch.cat([torch.zeros(n0, dtype=torch.long),
                      torch.ones(n1, dtype=torch.long)])
    out = enc(xy, attr, bidx, B, (H, W))
    assert out.shape == (B, 16, H, W)
    assert torch.isfinite(out).all()
    assert float(out[..., :, 20:].abs().sum()) == 0.0
    out.sum().backward()
    assert enc.net[0].weight.grad is not None
    out2 = enc(torch.zeros(0, 2), torch.zeros(0, 3),
               torch.zeros(0, dtype=torch.long), B, (H, W))
    assert out2.shape == (B, 16, H, W)
    assert float(out2.abs().sum()) == 0.0


def test_e2e_model_pillar_forward_and_grad():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    torch.manual_seed(0)
    m = E2EDEMGF(base=8, learn_threshold=False, in_ch=3,
                 encoder="pillar", pillar_dim=12)
    assert m.pillar is not None
    # paper-pure config contract: no learned-theta modules exist,
    # and nn.Module getattr-with-default must return None (train.py
    # builds optimizer groups on exactly this).
    assert getattr(m, "thresh", None) is None
    assert getattr(m, "point_head", None) is None
    B, H, W = 1, 64, 64
    x = torch.zeros(B, 3, H, W)              # supplies B/H/W only
    P = 4000
    pp = (torch.rand(P, 2) * (W - 1), torch.randn(P, 3),
          torch.zeros(P, dtype=torch.long))
    out = m(x, pp=pp)
    assert out["Y"].shape == (B, 1, H, W)
    out["Y"].mean().backward()
    assert m.pillar.net[0].weight.grad is not None


def test_dataset_emits_pillars_and_augment_keeps_pp_in_lockstep(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset, _augment, pp_collate
    d = tmp_path / "tileA"; d.mkdir()
    H = W = 64
    np.save(d / "depth_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "gt_dem_full.npy", np.random.rand(H, W).astype(np.float32))
    np.save(d / "intensity_full.npy", np.zeros((H, W), np.float32))
    np.save(d / "returns_full.npy", np.zeros((H, W), np.float32))
    n = 300
    xyz = np.column_stack([np.random.rand(n) * W * 0.5,
                           np.random.rand(n) * H * 0.5,
                           np.random.rand(n) * 4.0])
    np.savez(d / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n).astype(np.int64),
             intensity=np.random.randint(0, 4000, n).astype(np.float32),
             number_of_returns=np.random.randint(1, 6, n))
    ds = DEMTileDataset(str(tmp_path), ["tileA"], pixel_size=0.5,
                        out_size=32, n_points=128, emit_support=False,
                        augment=False, drop_page_cache="never",
                        radiometry=True, emit_pillars=True)
    s = ds[0]
    assert s["pp_xy"].shape == (n, 2)        # ALL points, variable length
    assert s["pp_attr"].shape == (n, 3)
    assert float(s["pp_xy"].min()) >= 0.0
    assert float(s["pp_xy"].max()) <= 32.0 + 1e-4
    b = pp_collate([ds[0], ds[0]])
    assert b["pp_xy"].shape == (2 * n, 2)
    assert b["pp_bidx"].tolist() == [0] * n + [1] * n
    assert b["input"].shape[0] == 2
    import torch as T
    pts = s["xy_pix"].clone()
    s2 = {"input": s["input"].clone(), "gt": s["gt"].clone(),
          "gt_mask": s["gt_mask"].clone(),
          "xy_pix": pts.clone(), "pp_xy": pts.clone()}
    np.random.seed(7)
    _augment(s2, 32)
    assert T.allclose(s2["pp_xy"], s2["xy_pix"])



def test_e2e_model_pillar_with_theta_stack():
    """User-ordered combo (#50): learned pillar projection + theta field +
    per-point head + column attention. theta-extra must consume the RASTER
    x (3 ch), not the pseudo image; forward returns a theta map and grads
    reach both the pillar MLP and the threshold head."""
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    torch.manual_seed(0)
    m = E2EDEMGF(base=8, learn_threshold=True, in_ch=3,
                 theta_extra_radiometry=True, point_theta=True,
                 point_context=True, encoder="pillar", pillar_dim=12)
    assert m.pillar is not None and m.thresh is not None
    assert m.point_head is not None and m._theta_extra
    B, H, W = 1, 64, 64
    x = torch.randn(B, 3, H, W)
    P = 3000
    pp = (torch.rand(P, 2) * (W - 1), torch.randn(P, 3),
          torch.zeros(P, dtype=torch.long))
    out = m(x, pp=pp)
    assert out["Y"].shape == (B, 1, H, W)
    assert out["theta"].shape == (B, 1, H, W)
    (out["Y"].mean() + out["theta"].mean()).backward()
    assert m.pillar.net[0].weight.grad is not None
    assert next(m.thresh.parameters()).grad is not None


def test_meanflow_head_loss_grad_and_sample():
    """MeanFlow head: eq.(13) target via JVP, finite loss, grads reach the
    head AND the conditioning field; one-step sampling deterministic."""
    from e2e_dem_gf.model.mf_head import MeanFlowHead
    torch.manual_seed(0)
    h = MeanFlowHead(cond_ch=8, hidden=32)
    B, P, H, W = 2, 600, 16, 16
    feat = torch.randn(B, 8, H, W, requires_grad=True)
    xy = torch.rand(P, 2) * (W - 1)
    attr = torch.randn(P, 3)
    bidx = torch.randint(0, B, (P,))
    dz = torch.randn(P) * 3.0
    msk = torch.ones(P)
    ztop = torch.tensor([10.0, 25.0])
    loss = h.loss(feat, xy, attr, bidx, dz, msk, ztop)
    assert torch.isfinite(loss)
    loss.backward()
    assert h.net[0].weight.grad is not None
    assert feat.grad is not None and torch.isfinite(feat.grad).all()
    s1 = h.sample_dz(feat.detach(), xy, attr, bidx, ztop, steps=1, seed=7)
    s2 = h.sample_dz(feat.detach(), xy, attr, bidx, ztop, steps=1, seed=7)
    assert s1.shape == (P,) and torch.allclose(s1, s2)
    s3 = h.sample_dz(feat.detach(), xy, attr, bidx, ztop, steps=2, seed=7)
    assert s3.shape == (P,) and torch.isfinite(s3).all()
    # all-masked batch is a clean zero
    z = h.loss(feat.detach(), xy, attr, bidx, dz, torch.zeros(P), ztop)
    assert float(z) == 0.0


def test_dataset_emits_p2p_targets(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset, pp_collate
    d = tmp_path / "tileA"; d.mkdir()
    H = W = 64
    np.save(d / "depth_full.npy",
            (np.random.rand(H, W) * 0.5 + 5.0).astype(np.float32))
    gt = np.full((H, W), 2.0, np.float32)
    gt[:, 56:] = np.nan                      # void stripe on the right
    np.save(d / "gt_dem_full.npy", gt)
    np.save(d / "intensity_full.npy", np.zeros((H, W), np.float32))
    np.save(d / "returns_full.npy", np.zeros((H, W), np.float32))
    n = 290
    xyz = np.column_stack([np.random.rand(n) * W * 0.5,
                           np.random.rand(n) * H * 0.5,
                           np.full(n, 5.0)])
    xyz2 = np.column_stack([np.random.rand(10) * 4 + 57.0,
                            np.random.rand(10) * H * 0.5,
                            np.full(10, 5.0)])
    xyz = np.vstack([xyz, xyz2])
    np.savez(d / "pts.npz", xyz=xyz,
             labels=np.random.randint(0, 2, n + 10).astype(np.int64),
             intensity=np.random.randint(0, 4000, n + 10).astype(np.float32),
             number_of_returns=np.random.randint(1, 6, n + 10))
    ds = DEMTileDataset(str(tmp_path), ["tileA"], pixel_size=0.5,
                        out_size=32, n_points=128, emit_support=False,
                        augment=False, drop_page_cache="never",
                        radiometry=True, emit_pillars=True, emit_p2p=True)
    s = ds[0]
    # the loader may drop points whose GT is NaN (no finite TIN -> no
    # label); the binding contract is ALIGNMENT with pp_xy, not a count.
    n_em = s["pp_xy"].shape[0]
    assert s["pp_dz"].shape == (n_em,)
    assert s["pp_dzm"].shape == (n_em,)
    assert n_em >= n                         # finite-GT points all kept
    m = s["pp_dzm"] > 0.5
    assert int(m.sum()) >= int(0.95 * n_em)  # interior points unmasked
    # dz = z - gt = 5 - 2 = 3 (zfloor shift cancels in the difference)
    assert float((s["pp_dz"][m] - 3.0).abs().max()) < 0.2
    # NaN-contaminated bilinear samples are masked + zeroed, never NaN
    assert torch.isfinite(s["pp_dz"]).all()
    b = pp_collate([ds[0], ds[0]])
    assert b["pp_dz"].shape[0] == 2 * n_em
    assert b["pp_dzm"].shape == b["pp_dz"].shape


def test_e2e_p2p_meanflow_joint_grad():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    torch.manual_seed(0)
    m = E2EDEMGF(base=8, learn_threshold=False, in_ch=3,
                 encoder="pillar", pillar_dim=12,
                 p2p_meanflow=True, mf_hidden=32)
    assert m.mf is not None
    B, H, W = 1, 64, 64
    P = 2000
    x = torch.zeros(B, 3, H, W)
    pp = (torch.rand(P, 2) * (W - 1), torch.randn(P, 3),
          torch.zeros(P, dtype=torch.long))
    out = m(x, pp=pp)
    loss = m.mf.loss(out["feat"], pp[0], pp[1], pp[2],
                     torch.randn(P), torch.ones(P), torch.tensor([20.0]))
    (loss + out["Y"].mean()).backward()
    assert m.mf.net[0].weight.grad is not None
    assert m.pillar.net[0].weight.grad is not None   # joint conditioning


def test_p2p_wiring_reaches_model_ctor():
    """Regression for the silent-fallthrough bug: the p2p_meanflow flag must
    be PASSED to E2EDEMGF in every entrypoint that builds a model from a
    config, and the p2p config must actually produce a head."""
    import pathlib
    import yaml
    root = pathlib.Path(__file__).resolve().parents[1]
    for f in ("train.py", "scripts/render_tile.py",
              "scripts/ablation_report.py"):
        src = (root / f).read_text()
        i = src.index("E2EDEMGF(")
        seg = src[i:i + 1500]
        assert "p2p_meanflow=cfg" in seg, f
        assert "gf_classifier=cfg" in seg, f
    cfg = yaml.safe_load(open(root / "configs/defra_p2p.yaml"))
    assert cfg["model"]["p2p_meanflow"] is True
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = E2EDEMGF(base=8, in_ch=3,
                 learn_threshold=cfg["model"]["learn_threshold"],
                 encoder=cfg["model"]["encoder"],
                 pillar_dim=12,
                 p2p_meanflow=cfg["model"]["p2p_meanflow"],
                 mf_hidden=32)
    assert m.mf is not None


def test_meanflow_head_actually_learns():
    """Regression for the divergence bug: grads existing is not enough --
    300 optimisation steps must IMPROVE one-step sampling on a synthetic
    deterministic task (paper-literal Alg. 1 with plain MSE diverges)."""
    from e2e_dem_gf.model.mf_head import MeanFlowHead
    torch.manual_seed(0)
    h = MeanFlowHead(cond_ch=8, hidden=64)
    opt = torch.optim.AdamW(h.parameters(), lr=2e-3)
    B, P, HW = 2, 4000, 16
    feat = torch.randn(B, 8, HW, HW)
    xy = torch.rand(P, 2) * (HW - 1)
    attr = torch.randn(P, 3)
    bidx = torch.randint(0, B, (P,))
    ztop = torch.tensor([20.0, 20.0])
    dz = (xy[:, 0] / (HW - 1) * 8.0) - 4.0 + 0.3 * attr[:, 0]
    msk = torch.ones(P)
    def rmse():
        s = h.sample_dz(feat, xy, attr, bidx, ztop, steps=1, seed=1)
        return float((s - dz).pow(2).mean().sqrt())
    before = rmse()
    for _ in range(500):
        opt.zero_grad(set_to_none=True)
        L = h.loss(feat, xy, attr, bidx, dz, msk, ztop)
        L.backward()
        opt.step()
    after = rmse()
    assert after < 0.35 * before, (before, after)
    assert after < 3.0, (before, after)   # approaching target std ~2.36


def test_gf_classifier_learns():
    """The learned GF decision must separate a synthetic residual-coded
    task well above chance within 200 steps (BCE on labels)."""
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    torch.manual_seed(0)
    m = E2EDEMGF(base=8, learn_threshold=False, in_ch=3,
                 gf_classifier=True)
    assert m.gfc is not None
    opt = torch.optim.AdamW(m.gfc.parameters(), lr=3e-3)
    B, N = 2, 1024
    feat = torch.zeros(B, m.gen.feat_ch, 8, 8)
    xy = torch.rand(B, N, 2) * 7
    gg = (torch.rand(B, N) < 0.5).float()
    resid = torch.where(gg > 0.5, torch.rand(B, N) * 0.3,
                        1.0 + torch.rand(B, N) * 3.0)
    zn = torch.zeros(B, N); inten = torch.zeros(B, N)
    nret = torch.zeros(B, N)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        lg = m.gf_logits(feat, xy, resid, zn, inten, nret)
        torch.nn.functional.binary_cross_entropy_with_logits(
            lg, gg).backward()
        opt.step()
    with torch.no_grad():
        acc = float(((torch.sigmoid(m.gf_logits(feat, xy, resid, zn,
                                                inten, nret)) > 0.5)
                     .float() == gg).float().mean())
    assert acc > 0.9, acc


def test_pair_epochs_links_nearest_earlier(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.pair_epochs import pair_epochs, parse_tile_id
    assert parse_tile_id(
        "TF2570_P_11757_20190620_20190620.copc__r0c1") == (
        "TF2570", "20190620", "r0c1")
    for date in ("20170510", "20190620", "20220301"):
        d = tmp_path / f"TF2570_P_1_{date}_{date}.copc__r0c1"
        d.mkdir()
        np.save(d / "gt_dem_full.npy",
                np.full((4, 4), float(date[:4]), np.float32))
    (tmp_path / "SS5846_P_9_20190120_20190120.copc__r1c0").mkdir()
    np.save(tmp_path / "SS5846_P_9_20190120_20190120.copc__r1c0" /
            "gt_dem_full.npy", np.zeros((4, 4), np.float32))
    rep = pair_epochs(tmp_path, write=True)
    assert rep["linked"] == 2 and rep["single_epoch"] == 1
    mid = tmp_path / "TF2570_P_1_20190620_20190620.copc__r0c1"
    pv = np.load(mid / "prev_dtm_full.npy")
    assert float(pv[0, 0]) == 2017.0   # nearest EARLIER, not latest


def test_dataset_emits_prev_features(tmp_path):
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset, pp_collate
    d = tmp_path / "t"; d.mkdir()
    H = W = 64
    gt = np.full((H, W), 5.0, np.float32)
    np.save(d / "gt_dem_full.npy", gt)
    np.save(d / "depth_full.npy", gt + 1.0)
    np.save(d / "intensity_full.npy", np.zeros((H, W), np.float32))
    np.save(d / "returns_full.npy", np.ones((H, W), np.float32))
    np.save(d / "prev_dtm_full.npy", gt - 2.0)   # prior terrain 2 m lower
    n = 400
    x = np.random.rand(n) * W; y = np.random.rand(n) * H
    np.savez(d / "pts.npz",
             xyz=np.column_stack([x, y, np.full(n, 5.1)]),
             labels=np.zeros(n, np.int64),
             intensity=np.zeros(n, np.float32),
             number_of_returns=np.ones(n, np.int64))
    ds = DEMTileDataset(str(tmp_path), ["t"], pixel_size=0.5, out_size=32,
                        n_points=128, emit_support=True, augment=False,
                        drop_page_cache="never", radiometry=True)
    b = pp_collate([ds[0]])
    assert "pp_prevdtm" in b and "pp_prevok" in b
    pv = b["pt_valid"] > 0.5
    assert float(b["pp_prevok"][pv].mean()) > 0.99
    # prev terrain is 2 m below the points (z=5.1, prev=3.0, zfloor-safe)
    diff = (b["pz"] - b["pp_prevdtm"])[pv]
    assert abs(float(diff.median()) - 2.1) < 0.15, float(diff.median())


def test_gf_temporal_head_dims_and_sentinel():
    from e2e_dem_gf.model.e2e_model import E2EDEMGF
    m = E2EDEMGF(base=8, learn_threshold=False, in_ch=3,
                 gf_classifier=True, gf_temporal=True)
    B, N = 2, 64
    feat = torch.zeros(B, m.gen.feat_ch, 8, 8)
    xy = torch.rand(B, N, 2) * 7
    z = torch.zeros(B, N)
    lg0 = m.gf_logits(feat, xy, z, z, z, z)            # sentinel path
    lg1 = m.gf_logits(feat, xy, z, z, z, z,
                      extra=torch.zeros(B, N, 3))
    assert lg0.shape == (B, N)
    assert torch.allclose(lg0, lg1)


def test_epoch_index_parse():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ix", "scripts/10_index_epochs.py")
    ix = ilu.module_from_spec(sp); sp.loader.exec_module(ix)
    xml = """<?xml version="1.0"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
<IsTruncated>true</IsTruncated>
<NextContinuationToken>TOK</NextContinuationToken>
<Contents><Key>data/UK/DEFRA/LIDAR_2019/copc/x_SJ5278_y.copc.laz</Key>
<Size>123</Size></Contents></ListBucketResult>"""
    keys, tok = ix.parse_list(xml)
    assert keys == [("data/UK/DEFRA/LIDAR_2019/copc/x_SJ5278_y.copc.laz",
                     123)] and tok == "TOK"
    assert ix.cell_of(keys[0][0]) == "SJ5278"


def test_pair_selection_budget():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("dl",
                                     "scripts/11_download_pairs.py")
    dl = ilu.module_from_spec(sp); sp.loader.exec_module(dl)
    rows = []
    for c, ys in (("AA1111", [2019, 2021, 2022]),
                  ("BB2222", [2020, 2022]), ("CC3333", [2022])):
        for y in ys:
            rows.append(dict(cell=c, year=str(y), key=f"k/{c}/{y}.laz",
                             bytes="100"))
    pairs, used = dl.select_pairs(rows, 1000)
    assert {p["cell"] for p in pairs} == {"AA1111", "BB2222"}
    p = {x["cell"]: x for x in pairs}
    assert (p["AA1111"]["prior_year"], p["AA1111"]["curr_year"]) == \
        (2021, 2022)
    assert used == 400
    pairs2, _ = dl.select_pairs(rows, 250)
    assert len(pairs2) == 1 and pairs2[0]["cell"] == "AA1111"


def test_prep_rasterizer():
    import importlib.util as ilu, numpy as np
    sp = ilu.spec_from_file_location("pp", "scripts/12_prep_pairs.py")
    pp = ilu.module_from_spec(sp); sp.loader.exec_module(pp)
    xi = np.array([0, 0, 1]); yi = np.array([0, 0, 1])
    v = np.array([1.0, 3.0, 5.0], np.float32)
    r = pp.binned("mean", xi, yi, v, 2, 2)
    assert r[0, 0] == 2.0 and r[1, 1] == 5.0
    assert np.isnan(r[0, 1]) and np.isnan(r[1, 0])
    r = pp.binned("max", xi, yi, v, 2, 2)
    assert r[0, 0] == 3.0


def test_fill_raster_preserves_gradient():
    import importlib.util as ilu, numpy as np
    sp = ilu.spec_from_file_location("fx", "scripts/13_fix_cache.py")
    fx = ilu.module_from_spec(sp); sp.loader.exec_module(fx)
    gy, gx = np.mgrid[0:64, 0:64].astype(np.float32)
    a = 0.3 * gy + 5.0
    holes = np.random.default_rng(0).random((64, 64)) < 0.7
    b = a.copy(); b[holes] = np.nan
    f = fx.fill_raster(b)
    assert np.isfinite(f).all()
    assert np.abs(f - a)[4:-4, 4:-4].max() < 0.5


def test_osgb_decode():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ts",
                                     "scripts/15_terrain_stratify.py")
    ts = ilu.module_from_spec(sp); sp.loader.exec_module(ts)
    assert ts.osgb_en("SU4400") == (444000, 100000)
    assert ts.osgb_en("SJ5278") == (352000, 378000)
    assert ts.osgb_en("TQ3080") == (530000, 180000)
    assert ts.osgb_en("TA0098") == (500000, 498000)


def test_terrain_classify():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ts",
                                     "scripts/15_terrain_stratify.py")
    ts = ilu.module_from_spec(sp); sp.loader.exec_module(ts)
    # coastal wins regardless of slope
    assert ts.classify(20, 0.5, 2, 0.5, 12, 1.5)[1] == "Coastal"
    assert ts.classify(15, 50, 80, 1.0, 12, 1.5)[1] == "Steep"
    assert ts.classify(5, 50, 80, 1.0, 12, 1.5)[1] == "Flat"
    # proxy mode: low + voids -> coastal
    assert ts.classify(5, None, 2.0, 0.7, 12, 1.5)[1] == "Coastal"


def test_crs_detect():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ts",
                                     "scripts/15_terrain_stratify.py")
    ts = ilu.module_from_spec(sp); sp.loader.exec_module(ts)
    gj_named = {"crs": {"properties": {"name":
                "urn:ogc:def:crs:EPSG::27700"}}}
    assert ts.crs_of(gj_named, (0, 0, 1, 1)) == 27700
    assert ts.crs_of({}, (-5.7, 49.9, 1.8, 55.8)) == 4326
    assert ts.crs_of({}, (90000, 10000, 655000, 1220000)) == 27700
    assert ts.crs_of(gj_named, (0, 0, 1, 1), override=4326) == 4326


def test_esri_json_extract():
    import pytest; pytest.importorskip("shapely")
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ts",
                                     "scripts/15_terrain_stratify.py")
    ts = ilu.module_from_spec(sp); sp.loader.exec_module(ts)
    esri = {"spatialReference": {"wkid": 27700},
            "features": [{"attributes": {"n": 1}, "geometry": {
                "rings": [[[0, 0], [0, 10], [10, 10], [10, 0],
                           [0, 0]]]}}]}
    gs = ts.extract_geoms(esri)
    assert len(gs) == 1 and abs(gs[0].area - 100.0) < 1e-6
    assert ts.crs_of(esri, gs[0].bounds) == 27700
    geo = {"features": [{"geometry": {"type": "Polygon",
           "coordinates": [[[0, 0], [0, 1], [1, 1], [1, 0],
                            [0, 0]]]}}]}
    assert len(ts.extract_geoms(geo)) == 1


def test_coast_target_lines():
    import pytest; pytest.importorskip("shapely")
    import importlib.util as ilu
    from shapely.geometry import LineString, Polygon, Point
    sp = ilu.spec_from_file_location("ts",
                                     "scripts/15_terrain_stratify.py")
    ts = ilu.module_from_spec(sp); sp.loader.exec_module(ts)
    ring = [(0, 0), (0, 1000), (1000, 1000), (1000, 0), (0, 0)]
    closed = LineString(ring)
    assert closed.boundary.is_empty        # the original bug, pinned
    tgt = ts.coast_target([closed])
    assert not tgt.is_empty
    assert abs(tgt.distance(Point(500, 500)) - 500.0) < 1e-6
    tgt2 = ts.coast_target([Polygon(ring)])
    assert abs(tgt2.distance(Point(500, 500)) - 500.0) < 1e-6


def test_export_helpers():
    import importlib.util as ilu
    import numpy as np
    sp = ilu.spec_from_file_location("ex", "scripts/17_export_laz.py")
    ex = ilu.module_from_spec(sp); sp.loader.exec_module(ex)
    assert ex.parse_rc("SW9072_2019_2022_r7c12") == (7, 12)
    tx, ty = ex.tile_origin(190037.4, 60012.9, r=2, c=3)
    assert tx == np.floor(190037.4 / 128) * 128 + 3 * 128
    assert ty == np.floor(60012.9 / 128) * 128 + 2 * 128


def test_fetch_selection():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ft", "scripts/16_fetch_copcs.py")
    ft = ilu.module_from_spec(sp); sp.loader.exec_module(ft)
    rows = [
        {"tile_id": "A_2019_2022_r0c0", "coast_km": "0.2", "slope_p90": "20"},
        {"tile_id": "B_2019_2022_r0c0", "coast_km": "5.0", "slope_p90": "30"},
        {"tile_id": "C_2019_2022_r0c0", "coast_km": "0.5", "slope_p90": "8"},
        {"tile_id": "D_2019_2022_r0c0", "coast_km": "0.9", "slope_p90": "15"},
    ]
    got = ft.select_steep_coastal(rows, coast_km=1.0, steep_deg=12, n=10)
    assert got == ["A_2019_2022_r0c0", "D_2019_2022_r0c0"]
    assert ft.parse_cell_year("SW9072_2019_2022_r7c7") == ("SW9072", "2022")


def test_fetch_key_resolution(tmp_path):
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("ft", "scripts/16_fetch_copcs.py")
    ft = ilu.module_from_spec(sp); sp.loader.exec_module(ft)
    assert ft.cell_of(
        "data/UK/DEFRA/LIDAR_2022/copc/SW9072_P_12_20220101.copc.laz") \
        == "SW9072"
    xml = ('<ListBucketResult xmlns='
           '"http://s3.amazonaws.com/doc/2006-03-01/">'
           '<Contents><Key>a/SW9072.copc.laz</Key><Size>10</Size></Contents>'
           '<Contents><Key>a/SW9072.copc.laz</Key><Size>99</Size></Contents>'
           '<IsTruncated>false</IsTruncated></ListBucketResult>')
    keys, tok = ft.parse_list(xml)
    assert len(keys) == 2 and tok is None
    idx = tmp_path / "idx.csv"
    idx.write_text("cell,year,key,bytes\n"
                   "SW9072,2022,small.laz,10\n"
                   "SW9072,2022,big.laz,500\n")
    got = ft.load_index(str(idx))
    assert got[("SW9072", "2022")][0] == "big.laz"   # largest kept


def test_scene_blend():
    import importlib.util as ilu
    import numpy as np
    sp = ilu.spec_from_file_location("sc", "scripts/18_export_scene_laz.py")
    sc = ilu.module_from_spec(sp); sp.loader.exec_module(sc)
    # edge feather: interior ~1, edge ~floor, monotone inward
    bbox = (0.0, 128.0, 0.0, 128.0)
    w_c = sc.edge_weight(np.array([64.0]), np.array([64.0]), bbox, 32.0)[0]
    w_e = sc.edge_weight(np.array([0.5]), np.array([64.0]), bbox, 32.0)[0]
    assert w_c > 0.9 and w_e < 0.1 and w_c > w_e
    # overlapping tiling covers every point at least once
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 300, 4000); y = rng.uniform(0, 300, 4000)
    cov = np.zeros(len(x), int)
    for m, _bb in sc.scene_tiles(x, y, 128.0, 32.0, 1):
        cov[m] += 1
    assert (cov >= 1).all()
    # max-binning + zfloor/ztop
    px = np.array([1.0, 1.0, 5.0]); py = np.array([1.0, 1.0, 5.0])
    pz = np.array([10.0, 12.0, 20.0])
    d, zf, zt, gx, gy = sc.tile_depth(px, py, pz, 0.0, 0.0)
    assert d[gy[1], gx[1]] == 12.0      # max kept in the shared cell
    assert zf == 12.0 and abs(zt - 8.0) < 1e-6   # max-binned cell


def test_gt_scene_render():
    import importlib.util as ilu
    import numpy as np
    sp = ilu.spec_from_file_location("gr", "scripts/19_render_gt_scene.py")
    gr = ilu.module_from_spec(sp); sp.loader.exec_module(gr)
    assert gr.parse_rc("SZ3084_2019_2021_r5c2") == (5, 2)
    a = np.zeros((256, 256), np.float32)
    b = np.ones((256, 256), np.float32)
    mos, rmin, cmin = gr.build_mosaic([(5, 1, a), (5, 2, b)])
    assert mos.shape == (256, 512) and rmin == 5 and cmin == 1
    assert mos[0, 0] == 0.0 and mos[0, 256] == 1.0   # placed by (r,c)
    dem = np.zeros((10, 10), np.float32)
    dem[:, 4] = np.arange(10) * 3.0 - 15.0           # col range 27 > any row
    axis, idx = gr.steepest_line(dem)
    assert (axis, idx) == (1, 4)


def test_gt_laz_points():
    import importlib.util as ilu
    import numpy as np
    sp = ilu.spec_from_file_location("gl", "scripts/20_export_gt_laz.py")
    gl = ilu.module_from_spec(sp); sp.loader.exec_module(gl)
    assert gl.parse_rc("TA1874_2021_2022_r3c9") == (3, 9)
    tx, ty = gl.tile_origin(190037.4, 60012.9, r=2, c=3)
    assert tx == np.floor(190037.4 / 128) * 128 + 3 * 128
    gt = np.array([[10.0, np.nan], [12.0, 13.0]], np.float32)
    X, Y, Z = gl.gt_points(gt, 1000.0, 2000.0, ps=0.5)
    assert len(X) == 3                              # NaN skipped
    # cell [row=0,col=0] -> centre at (+0.25, +0.25)
    assert abs(X[0] - 1000.25) < 1e-6 and abs(Y[0] - 2000.25) < 1e-6
    assert 13.0 in set(np.round(Z, 3))


def test_cross_index():
    import importlib.util as ilu
    import numpy as np
    sp = ilu.spec_from_file_location("cd", "scripts/21_cliff_diag.py")
    cd = ilu.module_from_spec(sp); sp.loader.exec_module(cd)
    g = np.zeros((10, 10), np.float32)
    g[:, 4] = np.arange(10) * 3.0 - 15.0          # col range 27 > any row
    assert cd.cross_index(g) == (1, 4)


def test_fetch_dtm_helpers():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("fd", "scripts/22_fetch_dtm.py")
    fd = ilu.module_from_spec(sp); sp.loader.exec_module(fd)
    # OSGB SW-corner decode (verified against known cells)
    assert fd.osgb_en("TA0098") == (500000, 498000)
    assert fd.osgb_en("SU4400") == (444000, 100000)
    assert fd.osgb_en("TA1874") == (518000, 474000)   # Holderness cliffs
    # response normalisation: nested product/year/resolution + label/uri
    resp = {"results": [
        {"product": {"label": "LIDAR Composite DTM"},
         "year": {"label": "2022"}, "resolution": {"id": "1"},
         "label": "ta18.tif", "uri": "https://x/ta18"},
        {"product": {"label": "LIDAR Composite First Return DSM"},
         "year": {"label": "2022"}, "resolution": {"id": "1"},
         "label": "ta18dsm.tif", "uri": "https://x/ta18dsm"}]}
    recs = list(fd.iter_results(resp))
    assert len(recs) == 2 and recs[0]["product"] == "LIDAR Composite DTM"
    # want(): product substring + resolution + year filter
    dtm = recs[0]
    assert fd.want(dtm, "LIDAR Composite DTM", "1", ["2022"])
    assert not fd.want(dtm, "LIDAR Composite DTM", "2", ["2022"])
    assert not fd.want(dtm, "LIDAR Composite DTM", "1", ["2019"])
    assert not fd.want(recs[1], "Composite DTM", "1", [])   # DSM rejected
    # new helpers: product->subdir, year tag, cells from filenames
    assert fd.product_subdir("LIDAR Composite DTM") == "dtm"
    assert fd.product_subdir("LIDAR Composite First Return DSM") == "dsm"
    assert fd.year_tag({"year": "2022"}) == "2022"
    assert fd.cells_from_names(["TA1874.copc.laz", "sz3084.laz",
                                "junk"]) == {"TA1874", "SZ3084"}


def test_eadtm_config_and_prep_wiring():  # pair + per-year EA DTM
    import yaml
    c = yaml.safe_load(open("configs/defra_eadtm.yaml"))
    assert c["model"]["encoder"] == "projection"        # de-pillared
    assert c["model"]["gf_classifier"] is True          # classifier kept
    assert c["model"]["gf_temporal"] is True             # temporal pair kept
    src = open("scripts/12_prep_pairs.py").read()
    assert "--gt-dtm-root" in src and "--gt-dtm-dir" in src
    assert 'str(row["curr_year"]), "dtm"' in src   # curr-year GT
    assert 'str(row["prior_year"]), "dtm"' in src  # prior-year prev_dtm
    assert "from e2e_dem_gf.data.gt_dtm import sample_external_dtm" in src


def test_search_aoi_retries(monkeypatch):
    import importlib.util as ilu
    import io, json, urllib.error
    sp = ilu.spec_from_file_location("fdr", "scripts/22_fetch_dtm.py")
    fd = ilu.module_from_spec(sp); sp.loader.exec_module(fd)
    calls = {"n": 0}

    class _Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        calls["n"] += 1
        if calls["n"] < 3:                       # two 400s, then success
            raise urllib.error.HTTPError(fd.API, 400, "bad", {},
                                         io.BytesIO(b"rate limited"))
        return _Resp(json.dumps({"results": []}).encode())

    monkeypatch.setattr(fd.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    out = fd.search_aoi([[[0, 0], [0, 1], [1, 1], [1, 0], [0, 0]]],
                        retries=5, backoff=0.0)
    assert out == {"results": []}
    assert calls["n"] == 3                        # retried twice, then ok


def test_fetch_bytes_combos(monkeypatch):
    import importlib.util as ilu
    import io, urllib.error, urllib.request
    sp = ilu.spec_from_file_location("fd3", "scripts/22_fetch_dtm.py")
    fd = ilu.module_from_spec(sp); sp.loader.exec_module(fd)
    seq = {"n": 0}
    class _R(io.BytesIO):
        headers = {"Content-Type": "application/zip"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def fake(req, timeout=0):
        seq["n"] += 1
        if seq["n"] == 1:                       # first combo 401s
            raise urllib.error.HTTPError(req.full_url, 401, "no", {}, None)
        r = _R(b"PK\x03\x04zipdata")           # later combo returns a zip
        return r
    monkeypatch.setattr(fd.urllib.request, "urlopen", fake)
    data = fd.fetch_bytes("https://x/tiles/.../TA1570")
    assert data[:2] == b"PK" and seq["n"] == 2


def test_want_dtm_and_keyfetch(monkeypatch):
    import importlib.util as ilu
    import io, urllib.error, urllib.request
    sp = ilu.spec_from_file_location("fd4", "scripts/22_fetch_dtm.py")
    fd = ilu.module_from_spec(sp); sp.loader.exec_module(fd)

    def rec(prod, yr, res):
        return {"product": prod, "year": yr, "resolution": res,
                "label": "x", "uri": "u"}
    # per-year DTM filtering: composite + NLP accepted by year; DSM rejected
    assert fd.want_dtm(rec("LIDAR Composite DTM", "2022", "1"),
                       ["DTM"], "1", ["2022"])
    assert fd.want_dtm(rec("National LIDAR Programme DTM", "2021", "1"),
                       ["DTM"], "1", ["2021"])
    assert not fd.want_dtm(rec("LIDAR Composite DTM", "2022", "1"),
                           ["DTM"], "1", ["2021"])          # wrong year
    assert not fd.want_dtm(rec("LIDAR Composite First Return DSM", "2022", "1"),
                           ["DTM"], "1", ["2022"])          # DSM excluded
    assert not fd.want_dtm(rec("LIDAR Composite DTM", "2022", "2"),
                           ["DTM"], "1", ["2022"])          # wrong res

    # key-header download path sends Ocp-Apim-Subscription-Key and returns binary
    seen = {}
    class _R(io.BytesIO):
        headers = {"Content-Type": "application/zip"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
    def fake(req, timeout=0):
        seen["url"] = req.full_url
        seen["hdr"] = req.headers
        return _R(b"PK\x03\x04data")
    monkeypatch.setattr(fd.urllib.request, "urlopen", fake)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    data = fd.fetch_bytes("https://x/tiles/.../TA1570", api_key="SECRET")
    assert data[:2] == b"PK"
    # gblidar transports the key in the query string (bare GET)
    assert "subscription-key=SECRET" in seen["url"]


def test_select_cells_tilemap_and_selection():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("sc", "scripts/23_select_cells.py")
    sc = ilu.module_from_spec(sp); sp.loader.exec_module(sc)

    # 1 km cell -> 5 km tile (verified OSGB references)
    assert sc.cell_to_5km("TA1874") == "TA17se"   # E518000 N474000
    assert sc.cell_to_5km("TA0098") == "TA09nw"   # E500000 N498000
    assert sc.cell_to_5km("SU4400") == "SU40sw"   # E444000 N100000
    # a cell in the SW of its 10 km square
    assert sc.cell_to_5km("TA1070") == "TA17sw"   # E510000 N470000

    # stratified selection: top steep-frac by relief + an even spread of the rest
    reliefs = {"a": 10.0, "b": 8.0, "c": 6.0, "d": 4.0, "e": 2.0, "f": 0.0}
    out = sc.select_tiles(reliefs, k=4, steep_frac=0.5, seed=0)
    assert len(out) == 4
    assert out[0] == "a" and out[1] == "b"        # two steepest always kept
    assert "c" in out or "d" in out               # spread reaches mid relief
    assert len(set(out)) == 4                      # no duplicates

    # steep-frac 1.0 -> all from the top; NaN reliefs sort last
    top = sc.select_tiles({"a": 1.0, "b": 2.0, "c": float("nan")}, k=2,
                           steep_frac=1.0)
    assert set(top) == {"a", "b"}
    assert "c" not in top


def test_gather_cells_preserves_manifest_order(tmp_path):
    import importlib.util as ilu, csv, types
    sp = ilu.spec_from_file_location("fd5", "scripts/22_fetch_dtm.py")
    fd = ilu.module_from_spec(sp); sp.loader.exec_module(fd)
    m = tmp_path / "m.csv"
    with open(m, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cell"])
        for c in ["TQ3080", "TA1874", "TA1874", "SU4400"]:   # dup TA1874
            w.writerow([c])
    a = types.SimpleNamespace(cells=None, sel=None, from_manifest=str(m),
                              from_copc_dir=None)
    got = fd.gather_cells(a)
    assert got == ["TQ3080", "TA1874", "SU4400"]   # order kept, deduped


def test_gt_dtm_rasterio_available_is_bool():
    from e2e_dem_gf.data.gt_dtm import rasterio_available
    assert isinstance(rasterio_available(), bool)


def test_probe_dtm_osgb_decode():
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("pd", "scripts/24_probe_dtm.py")
    pd = ilu.module_from_spec(sp); sp.loader.exec_module(pd)
    assert pd.osgb_en("TA1874") == (518000, 474000)
    assert pd.osgb_en("SU4400") == (444000, 100000)


def test_sample_external_dtm_nodata_safe(tmp_path):
    # regression: rasterio.merge returned an all-zero array when the EA nodata
    # (-3.4e38) "could not be represented", silently corrupting the GT. The
    # manual mosaic must return real elevations and mask nodata to NaN.
    import pytest
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import from_origin
    from e2e_dem_gf.data.gt_dtm import sample_external_dtm
    NOD = np.float32(-3.4028234663852886e+38)

    def make(path, ox, oy, res=1.0, w_m=200, h_m=200):
        W = int(w_m / res); H = int(h_m / res)
        xs = ox + (np.arange(W) + 0.5) * res
        ys = oy + (np.arange(H) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys)
        elev = (0.01 * (gx - ox) + 0.02 * (gy - oy)).astype(np.float32)
        elev = elev[::-1, :]            # north-up: row 0 = top (max y)
        elev[:20, :20] = NOD            # a nodata corner (NW)
        tr = from_origin(ox, oy + h_m, res, res)
        with rasterio.open(path, "w", driver="GTiff", height=H, width=W, count=1,
                           dtype="float32", crs="EPSG:27700", transform=tr,
                           nodata=NOD) as ds:
            ds.write(elev, 1)

    make(str(tmp_path / "A.tif"), 230000, 120000)
    out = sample_external_dtm(str(tmp_path), (230000.0, 120000.0), 0.5, 128, 128)
    assert out is not None
    assert np.isfinite(out).mean() > 0.5          # not the empty-None path
    assert np.nanmax(out) > 0.5                    # NOT all zeros (the bug)
    assert np.nanmax(out) < 50 and np.nanmin(out) > -100   # no sentinel leak

    # a window entirely inside the nodata corner -> None (all-nodata), never 0
    out2 = sample_external_dtm(str(tmp_path), (230000.0, 120180.0), 0.5, 40, 40)
    assert out2 is None or np.isnan(out2).any()


def test_gf_label_from_dtm_residual(tmp_path):
    # SOFT decaying GF target from the EA DTM: groundness is 1 within
    # gf_ground_below of the bare earth, then exp(-(excess/scale)^2) above --
    # no hard non-ground cutoff. Returns near the DTM -> ~1, far -> ~0, and
    # the middle is a continuous soft value. With no soft/band and no class-2
    # every point is non-ground (the original bug).
    import pytest
    pytest.importorskip("torch")
    import numpy as np
    from e2e_dem_gf.data.dataset import DEMTileDataset

    H = W = 256
    xs = np.arange(W) * 0.5
    ys = np.arange(H) * 0.5
    gx2, gy2 = np.meshgrid(xs, ys)
    gt = (100.0 + 0.05 * gx2 + 0.05 * gy2).astype(np.float32)
    depth = gt.copy()

    rng = np.random.default_rng(0)
    n = 600
    pxy = rng.uniform(2, 124, size=(n, 2)).astype(np.float32)
    surf = 100.0 + 0.05 * pxy[:, 0] + 0.05 * pxy[:, 1]
    dz = np.tile([0.0, 0.5, 5.0], n // 3 + 1)[:n]      # on / soft / far
    z = (surf + dz).astype(np.float32)
    xyz = np.column_stack([pxy[:, 0], pxy[:, 1], z]).astype(np.float32)
    labels = np.ones(n, np.int64)                       # all non-ground in cache

    d = tmp_path / "TZ0000_2020_2021_r0c0"
    d.mkdir()
    np.save(d / "depth_full.npy", depth)
    np.save(d / "gt_dem_full.npy", gt)
    np.savez(d / "pts.npz", xyz=xyz, labels=labels,
             intensity=np.zeros(n, np.float32),
             number_of_returns=np.ones(n, np.int64))

    def run(**kw):
        ds = DEMTileDataset(str(tmp_path), [d.name], pixel_size=0.5,
                            out_size=256, n_points=300, augment=False,
                            radiometry=False, **kw)
        s = ds[0]
        return s["gt_ground"].numpy(), s["pt_valid"].numpy()

    g, v = run(gf_ground_below=0.1, gf_soft_scale=0.7)
    assert v.min() == 1.0 and v.max() == 1.0           # soft target: all valid
    assert g.min() >= 0.0 and g.max() <= 1.0           # groundness in [0,1]
    assert g.max() > 0.9                               # on-surface returns ~1
    assert g.min() < 0.1                               # far returns ~0
    assert ((g > 0.3) & (g < 0.9)).any()               # genuine soft middle

    g0, v0 = run()                                      # no soft, no class-2
    assert g0.sum() == 0                                # the original bug
