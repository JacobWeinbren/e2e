"""A DataLoader worker SIGKILL must be a recoverable event, not a crash.

Simulates the shared-host OOM killer: consume a few batches, SIGKILL a live
worker, and require the resilient wrapper to rebuild and deliver the full
epoch's batch count.
"""
import os
import signal
import subprocess
import sys
import time

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import _ResilientLoader, _loader_ctx  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


class _SlowDS(Dataset):
    def __len__(self):
        return 96

    def __getitem__(self, i):
        time.sleep(0.02)
        return torch.full((4,), float(i)), i


def _worker_pids():
    out = subprocess.run(["pgrep", "-P", str(os.getpid())],
                         capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def test_worker_sigkill_recovery():
    tr = {"num_workers": 2, "loader_mp_context": "fork"}

    def mk(nw):
        return DataLoader(_SlowDS(), batch_size=8, num_workers=nw,
                          multiprocessing_context=_loader_ctx(
                              {**tr, "num_workers": nw}),
                          prefetch_factor=2 if nw > 0 else None)

    rl = _ResilientLoader(mk, 2, tag="test")
    got, killed = 0, False
    for _b, _idx in rl:
        got += 1
        if got == 3 and not killed:
            pids = _worker_pids()
            assert pids, "expected live fork workers"
            os.kill(pids[0], signal.SIGKILL)
            killed = True
    assert killed
    assert got == len(rl) == 12, f"expected all 12 batches, got {got}"
    assert rl.deaths >= 1, "the kill should have been observed and recovered"


def test_aimd_degrade_and_recover():
    built = []

    def mk(nw):
        built.append(nw)
        return DataLoader(_SlowDS(), batch_size=8, num_workers=0)

    rl = _ResilientLoader(mk, 16, tag="aimd")
    # isolated kills spread far apart must NOT degrade
    for _ in range(3):
        rl._record_death(0, 10)
        rl._total += _ResilientLoader.DEGRADE_WINDOW + 1
    assert rl.nw == 16
    # a CLUSTER (3 within the window) halves
    for _ in range(3):
        rl._record_death(0, 10)
        rl._total += 10
    assert rl.nw == 8
    # sustained clean batches recover toward configured count
    rl._clean = _ResilientLoader.RECOVER_AFTER
    assert rl._maybe_recover() and rl.nw == 16
    assert rl._maybe_recover() is False  # already at configured count
