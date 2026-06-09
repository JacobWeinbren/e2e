"""Lazy exports: importing this package does NOT import torch. The numpy
projection and (elsewhere) the data tools therefore work without torch;
torch is pulled only when a torch-backed symbol is actually accessed."""
import importlib

_LAZY = {
    "ProjectionConfig": ".projection", "depth_map_numpy": ".projection",
    "depth_map_torch": ".projection", "normalise": ".projection",
    "denormalise": ".projection",
    "Generator": ".generator", "Discriminator": ".discriminator",
    "ESIA": ".esia", "ThresholdHead": ".threshold_head",
    "gf_hinge_loss": ".threshold_head", "tv_loss": ".threshold_head",
    "sample_raster": ".threshold_head", "E2EDEMGF": ".e2e_model",
}
__all__ = list(_LAZY) + ["losses"]


def __getattr__(name):
    if name == "losses":
        return importlib.import_module(".losses", __name__)
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(mod, __name__), name)
