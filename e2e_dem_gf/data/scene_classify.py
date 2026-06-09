"""Map per-tile features -> one of the nine OpenGF scene categories.

OpenGF definitions (Qin et al. 2021, Sec. 3.2):
  Metropolis : flat + dense/very-large buildings  -> S1 large roofs,
                                                       S2 dense roofs
  Small City : flat/rugged + many mid buildings   -> S3 flat, S4 undulating,
                                                       S5 rugged
  Village    : natural ground + few buildings      -> S6 scattered
  Mountain   : slope + dense/sparse vegetation      -> S7 gentle+dense veg,
                                                       S8 steep+sparse,
                                                       S9 steep+dense

These thresholds are a transparent heuristic. Calibrate against a handful
of hand-labelled tiles, or swap in a learned terrain-scene classifier
(e.g. Qin et al.'s 3D-Terrain-Recognition net) for `classify_scene`.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class SceneThresholds:
    slope_mountain: float = 8.0      # deg, median slope -> mountain regime
    slope_steep: float = 15.0        # deg, steep vs gentle within mountain
    veg_dense: float = 0.25          # veg fraction -> "dense vegetation"
    build_metro: float = 0.22        # building fraction -> metropolis
    build_city: float = 0.04         # building fraction -> small city
    large_roof_m2: float = 1800.0    # largest footprint -> S1 vs S2
    rough_flat: float = 1.5          # slope-IQR deg: <flat
    rough_rugged: float = 4.5        # slope-IQR deg: >rugged


PRIME = {1: "Metropolis", 2: "Metropolis", 3: "Small City", 4: "Small City",
         5: "Small City", 6: "Village", 7: "Mountain", 8: "Mountain",
         9: "Mountain"}


def classify_scene(f: dict, t: SceneThresholds = SceneThresholds()) -> int:
    """Return S in 1..9."""
    slope = f.get("slope_med_deg", 0.0) or 0.0
    rough = f.get("slope_rough_deg", 0.0) or 0.0
    bf = f.get("build_frac", 0.0)
    vf = f.get("veg_frac", 0.0)
    bmax = f.get("build_max_area_m2", 0.0)

    # 1) Mountain regime: steep, or sloped-and-vegetated
    if slope >= t.slope_steep or (slope >= t.slope_mountain and vf >= t.veg_dense):
        if slope >= t.slope_steep:
            return 9 if vf >= t.veg_dense else 8        # steep dense / sparse
        return 7                                         # gentle slope + dense veg
    # 2) Metropolis: lots of buildings
    if bf >= t.build_metro:
        return 1 if bmax >= t.large_roof_m2 else 2
    # 3) Small City: some buildings -> split by ground ruggedness
    if bf >= t.build_city:
        if rough < t.rough_flat:
            return 3
        return 5 if rough >= t.rough_rugged else 4
    # 4) Village: few buildings, natural ground
    return 6


def scene_name(s: int) -> str:
    sub = {1: "S1 metropolis/large-roofs", 2: "S2 metropolis/dense-roofs",
           3: "S3 city/flat", 4: "S4 city/undulating", 5: "S5 city/rugged",
           6: "S6 village/scattered", 7: "S7 mountain/gentle+dense-veg",
           8: "S8 mountain/steep+sparse-veg", 9: "S9 mountain/steep+dense-veg"}
    return sub.get(s, f"S{s}")
