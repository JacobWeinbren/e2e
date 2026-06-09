from e2e_dem_gf.data.stratify import stratified_split

def test_flat_capped_and_disjoint():
    man = [{"tile_id": f"S{s}_{i}", "scene": s}
           for s, n in {3: 60, 6: 400, 8: 12}.items() for i in range(n)]
    sp = stratified_split(man, train_frac=0.25, val_min=5, val_max=10)
    assert sp["by_scene"]["S6"]["train"] == 100      # 25% of 400
    assert set(sp["train"]).isdisjoint(sp["val"])
    assert all(v["val"] <= 10 for v in sp["by_scene"].values())
