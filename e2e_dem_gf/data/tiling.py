"""Split a scene's points into square tiles. step = tile_size - overlap.
Non-overlapping (overlap=0) for training tiles a la OpenGF (500 m); use a
positive overlap for inference so central regions can be merged."""
from __future__ import annotations
import numpy as np


def tile_indices(xy: np.ndarray, tile_size: float = 500.0,
                 overlap: float = 0.0, min_points: int = 2000):
    """Yield dicts: {row,col, x0,y0, mask (bool over xy)}."""
    step = tile_size - overlap
    assert step > 0, "overlap must be < tile_size"
    xmin, ymin = xy.min(0)
    xmax, ymax = xy.max(0)
    ncol = max(1, int(np.ceil((xmax - xmin - overlap) / step)))
    nrow = max(1, int(np.ceil((ymax - ymin - overlap) / step)))
    tiles = []
    for r in range(nrow):
        for c in range(ncol):
            x0 = xmin + c * step
            y0 = ymin + r * step
            m = ((xy[:, 0] >= x0) & (xy[:, 0] < x0 + tile_size) &
                 (xy[:, 1] >= y0) & (xy[:, 1] < y0 + tile_size))
            if int(m.sum()) >= min_points:
                tiles.append({"row": r, "col": c, "x0": float(x0),
                              "y0": float(y0), "mask": m})
    return tiles
