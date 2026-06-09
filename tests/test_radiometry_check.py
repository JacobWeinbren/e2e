import sys, os
import importlib.util
import numpy as np
import torch

_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "scripts", "09_check_radiometry.py")
spec = importlib.util.spec_from_file_location("chk", _p)
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)


def test_shuffle_preserves_marginal_destroys_layout():
    rng = np.random.default_rng(0)
    x = torch.zeros(3, 8, 8)
    x[1] = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    y = chk.shuffle_channel(x, 1, rng)
    assert torch.equal(x[0], y[0]) and torch.equal(x[2], y[2])  # others intact
    assert torch.equal(torch.sort(y[1].reshape(-1)).values,
                       torch.sort(x[1].reshape(-1)).values)     # marginal kept
    assert not torch.equal(y[1], x[1])                          # layout gone


def test_chan_stats_flags_fields():
    st = chk.chan_stats(np.array([0.0, 0.0, 0.5, -1.0, 1.0, np.nan]))
    assert st["n"] == 5 and st["zero"] == 0.4
    assert abs(st["sat"] - 0.4) < 1e-9                          # the +/-1 pair
