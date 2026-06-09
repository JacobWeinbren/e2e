import numpy as np
from e2e_dem_gf.data.scene_features import compute_features
from e2e_dem_gf.data.scene_classify import classify_scene, PRIME

def _plane(n, slope, rough, rng):
    x = rng.uniform(0, 200, n); y = rng.uniform(0, 200, n)
    return np.c_[x, y, 50 + slope * x + rng.normal(0, rough, n)]

def test_mountain_vs_village():
    rng = np.random.default_rng(1)
    mtn = _plane(40000, 0.32, 0.4, rng)
    vx = rng.uniform(0, 200, 50000); vy = rng.uniform(0, 200, 50000)
    veg = np.c_[vx, vy, 50 + 0.32 * vx + rng.uniform(1, 8, len(vx))]
    xyz = np.vstack([mtn, veg]); cls = np.r_[np.full(len(mtn), 2), rng.choice([3,4,5], len(veg))]
    f = compute_features(xyz, cls, np.array([0., 0.]), 1.0, 200, 200)
    assert PRIME[classify_scene(f)] == "Mountain"
