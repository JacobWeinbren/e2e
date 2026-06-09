import numpy as np
from e2e_dem_gf.scene.representation import build, CHANNELS

def test_shape_and_slope_signal():
    rng = np.random.default_rng(0)
    def tile(slope):
        x = rng.uniform(0, 300, 40000); y = rng.uniform(0, 300, 40000)
        return np.c_[x, y, 50 + slope * x + rng.normal(0, 0.2, 40000)]
    flat = build(tile(0.01), np.ones(40000, bool), size=96, n_views=2)
    steep = build(tile(0.4), np.ones(40000, bool), size=96, n_views=2)
    si = CHANNELS.index("slope_deg")
    assert flat.shape == (2, len(CHANNELS), 96, 96)
    assert np.isnan(flat).sum() == 0
    assert steep[:, si].mean() > flat[:, si].mean()
