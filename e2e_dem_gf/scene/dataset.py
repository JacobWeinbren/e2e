"""Datasets that yield (V,C,S,S) representations + scene label.

OpenGFSceneDataset reads OpenGF tiles (.laz/.las or ASCII; ground = ASPRS
class 2 by default) and caches the representation. It is robust to an
unreadable/corrupt tile: such a tile is logged once and replaced by another
random sample, so one bad file never aborts training. PrepTileDataset reads
the DEFRA preprocess cache (pts.npz, labels 1=NG/0=GR) for inference.
"""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .representation import build


class OpenGFSceneDataset(Dataset):
    def __init__(self, items, size=128, n_views=3, cache_dir=None,
                 augment=True, ground_class=(2, 9)):
        # items: list of (point_file_path, label_int)
        self.items = list(items); self.size = size; self.nv = n_views
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.augment = augment; self.gc = ground_class
        self._bad = set()

    def __len__(self):
        return len(self.items)

    def _repr(self, path):
        if self.cache:
            cp = self.cache / (Path(path).stem + f"_v{self.nv}_s{self.size}.npy")
            if cp.exists():
                return np.load(cp)
        from ..data.copc_io import read_points_any
        xyz, cls = read_points_any(path)
        is_g = (np.isin(cls, np.asarray(self.gc))
                if cls is not None else np.zeros(len(xyz), bool))
        r = build(xyz, is_g, size=self.size, n_views=self.nv)
        if self.cache:
            np.save(cp, r)
        return r

    def __getitem__(self, i):
        for _ in range(8):
            path, y = self.items[i]
            try:
                r = self._repr(path)
                break
            except Exception as e:           # corrupt/unreadable tile -> skip it
                if path not in self._bad:
                    self._bad.add(path)
                    print(f"[scene] skipping unreadable {Path(path).name}: "
                          f"{type(e).__name__}", flush=True)
                i = random.randrange(len(self.items))
        else:
            raise RuntimeError("too many unreadable tiles in the dataset")
        if self.augment:
            r = np.roll(r, np.random.randint(self.nv), axis=0)      # view order
            if np.random.rand() < 0.5:
                r = r[:, :, :, ::-1].copy()
        return torch.from_numpy(r).float(), int(y)


class PrepTileDataset(Dataset):
    """DEFRA preprocess tiles -> representation (for inference)."""
    def __init__(self, prep_root, tile_ids, size=128, n_views=3):
        self.root = Path(prep_root); self.ids = list(tile_ids)
        self.size = size; self.nv = n_views

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tid = self.ids[i]
        z = np.load(self.root / tid / "pts.npz")
        xyz = z["xyz"].astype(np.float64); is_g = (z["labels"] == 0)
        r = build(xyz, is_g, size=self.size, n_views=self.nv)
        return torch.from_numpy(r).float(), tid
