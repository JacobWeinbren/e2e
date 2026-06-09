"""DEFRA point-cleaning policy: by default NOTHING is dropped -- noise (7/18)
and withheld returns stay in the cloud and the ground-filter labels them
non-ground. Dropping is opt-in only (the preprocess --drop_* flags)."""
import numpy as np
from e2e_dem_gf.data.copc_io import clean_mask, NOISE_CLASSES


def test_default_keeps_everything_including_noise():
    # the policy change: noise is NOT stripped before projection by default
    cls = np.array([2, 2, 7, 6, 18, 5, 2], np.uint8)
    keep = clean_mask(cls, flags=None)
    assert keep.all(), "default clean_mask must keep all points (noise included)"


def test_noise_droppable_on_optin():
    cls = np.array([2, 2, 7, 6, 18, 5, 2], np.uint8)
    keep = clean_mask(cls, flags=None, drop_noise=True)
    assert keep.tolist() == [True, True, False, True, False, True, True]


def test_withheld_kept_by_default_droppable_on_optin():
    cls = np.array([2, 2, 2], np.uint8)
    flags = {"withheld": np.array([False, True, False]),
             "overlap": np.zeros(3, bool)}
    assert clean_mask(cls, flags).all()                       # kept by default
    assert clean_mask(cls, flags, drop_withheld=True).tolist() == [True, False, True]


def test_overlap_kept_by_default_droppable_on_optin():
    cls = np.array([2, 2], np.uint8)
    flags = {"withheld": np.zeros(2, bool), "overlap": np.array([False, True])}
    assert clean_mask(cls, flags).tolist() == [True, True]
    assert clean_mask(cls, flags, drop_overlap=True).tolist() == [True, False]


def test_noise_constant():
    assert set(NOISE_CLASSES) == {7, 18}
