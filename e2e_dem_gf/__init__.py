"""End-to-end DEM generation & ground filtering from ALS point clouds.
Faithful reconstruction of Xu et al. (IEEE TGRS 2026) + a learnable
per-pixel ground-threshold field. Submodules import torch/laspy lazily;
the data tools (scene classification, stratify, metrics) work without them.
"""
__version__ = "0.1.0"
