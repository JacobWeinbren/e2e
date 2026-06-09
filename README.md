# End-to-End DEM Generation & Ground Filtering from ALS Point Clouds

A from-scratch PyTorch implementation of **Xu et al., "End-to-End High-Quality
DEM Generation and Ground Filtering From ALS Point Clouds" (IEEE TGRS 2026)**,
plus a UK DEFRA data pipeline, OpenGF-style scene stratification, and clean
DTM-error visualisations. It also adds one extension beyond the paper — a
**learnable per-pixel ground-threshold field** — described below.

Built for a single **RTX PRO 6000 (Blackwell, 96 GB)** box; every step has the
requested optimisations wired in (torch.compile, bf16 AMP, channels_last,
TF32, many DataLoader workers, cached depth maps).

---

## The two design questions you raised

**1. The threshold has to vary *within* a tile, not just between tiles.**
Xu's GF rule is `ground iff |z - DEM(x,y)| < theta`, with a single scalar
`theta` per dataset (their future work proposes making it "learnable per
terrain complexity"). A per-tile scalar is wrong twice over: it is
*discontinuous between tiles* (seams, even though the merged DEM is
continuous) **and** *constant within a tile* (the right threshold is looser
over rough/steep ground where the DEM is less certain, tighter over flat
ground). Both problems disappear if `theta` is a **continuous, conv-decoded
raster** `theta(x,y)` the same size as the DEM (`model/threshold_head.py`):
it varies smoothly *inside* each tile by construction, and at inference it is
merged across overlaps with the *same* cosine feather as the DEM
(`gf/infer.py`), so classifying once on the merged grid has no seam. It is
trained end-to-end through a **soft** classification loss
`P_ground = sigmoid((theta - |z - DEM|)/tau)` against the point labels you
already have — no ground-truth `theta` is needed — plus a TV smoothness term.
Set `model.learn_threshold: false` to fall back to the paper's scalar.

**2. Visualise DTM error by height, not point misclassifications.** Agreed,
and here is the reasoning made precise. A red/blue point-error map weights
every misclassified point equally and its apparent density scales with scan
density — it answers *"how many points are wrong"*, not *"how wrong is the
DTM"*. The quantity that actually feeds downstream use is the elevation error
`|z_pred - z_ref|` on the grid, i.e. the **per-pixel RMSE contribution**. It
is density-independent and it exposes the failure mode that matters most: a
*single* mislabelled point in a sparse-ground area produces a tall protruding
spike, while many errors in dense ground wash out under interpolation. So
`viz/dtm_error.py` renders error magnitude over a hillshade with a colour
scale that lets the rare consequential spikes stand out, alongside an error
CDF with RMSE/p95/p99. (See the sample figure shipped alongside this repo.)

---

## Method (faithful to the paper)

1. **Upward-perspective Gaussian projection** (`model/projection.py`, Eq. 1):
   flip elevation and splat each point with a truncated Gaussian
   (`rho = 10 px`), take the per-pixel max -> a smooth, density-robust
   lower-envelope depth map. GPU (chunked `scatter_reduce`) and numpy
   reference implementations.
2. **GAN generator with ESIA** (`model/{generator,esia}.py`, Eqs. 2-5):
   8 residual blocks (GroupNorm+Swish), downsample x4 to 1/16; decoder with
   ESIA at 1/16 and 1/8 producing two coarse DEMs, global attention at 1/8,
   coarse-to-fine to the final DEM.
3. **PatchGAN discriminator** (`model/discriminator.py`, hinge loss).
4. **Losses** (`model/losses.py`, Eqs. 6-8): multiscale Charbonnier +
   hinge adversarial + VQGAN-style adaptive adversarial weight.
5. **Ground filtering**: threshold the point–DEM residual (scalar per paper,
   or the learnable `theta` field).

---

## Data pipeline (UK DEFRA / Environment Agency)

- **Download** (`data/download_defra.py`): anonymous S3 from the
  `open-lidar-data` bucket, **multiple years**, geographic floor-fill +
  temporal interleave, **capped at a total byte budget (default 200 GB)**.
- **Preprocess** (`data/preprocess.py`): split into 500 m tiles; build the GT
  DEM by TIN-rasterising the **existing ASPRS class-2 (ground)** points
  (the same supervision basis OpenGF used); compute terrain/land-cover
  features and **classify each tile into one of the 9 OpenGF scenes**
  (`data/scene_features.py`, `data/scene_classify.py`); cache the depth map +
  GT DEM + points. The depth map uses the **exact per-point Gaussian splat**
  (Eq. 1) and the GT uses the **full-resolution TIN** by default, matching the
  paper; `--fast_projection` / `--decimate_gt` opt into faster near-exact
  variants (see `DEVIATIONS.md`). Exact projection splats every point, so GPU
  preprocessing is recommended.
- **Stratify** (`data/stratify.py`): **25 % of every scene type** into
  training (so abundant flat countryside cannot dominate) and **5–10
  validation tiles per type**. `balance: true` instead takes an equal count
  per type.
- **Evaluate** (`evaluate.py`): per-scene OA / IoU1 / IoU2 / DEM RMSE / p95,
  a per-scene RMSE bar, and a DTM-error figure per category.

### Scene classification: heuristic vs learned
Two interchangeable classifiers assign each tile its OpenGF scene:

* **Heuristic** (`data/scene_classify.py`, zero training): a decision tree over
  geometric features (median ground slope + spread, building fraction +
  largest roof footprint, vegetation fraction). Hand-set thresholds, brittle
  across the UK — fine as a fallback / cold start.
* **Learned, recommended** (`e2e_dem_gf/scene/`, after Qin et al.): a terrain
  scene-recognition net **trained on OpenGF's own scene labels**. Each tile is
  encoded as a **multi-view, multimodal 2-D representation** (nDSM, ground-
  surface shape, slope, roughness, log-density, rendered at several rotations)
  and classified by a CNN with **feature- and decision-level fusion** (`TLFNet`).
  Train at the **4 prime** scenes (default, robust) or **9 sub**-scenes.
  Train on OpenGF, then apply to DEFRA (it overwrites the manifest scene
  column, so the stratified split uses the learned label):

  ```
  bash scripts/03_scene_train.sh   # auto-downloads OpenGF (Google Drive) + trains
  bash scripts/04_scene_apply.sh   # relabel DEFRA tiles with the learned model
  ```
  OpenGF is pulled with `gdown` from a public Drive folder whose four
  sub-folders -- **Metropolis / SmallCity / Village / Mountain** -- *are* the
  prime-scene labels (no CSV: the sub-folder a tile sits in is its class).

  Note the **domain shift**: OpenGF is NL/NZ/US/CA at 6-14 pts/m^2, DEFRA is UK
  at ~0.85-4.4. Rasterising to a fixed grid + a density channel softens it; a
  handful of hand-labelled DEFRA tiles to fine-tune helps most. (`scene/train.py`
  also supports a `tile_id,scene` CSV or an `S1`-token layout via
  `--label_source csv|token` if you want the 9 sub-scenes instead of the 4
  prime folders.)

---

## Install & run

```bash
pip install -e .            # or: pip install -r requirements.txt
# install the torch CUDA wheel matching your driver, e.g.:
#   pip install torch --index-url https://download.pytorch.org/whl/cu124

bash scripts/01_download.sh     # DEFRA LiDAR, capped at ~200 GB
bash scripts/02_preprocess.sh   # project + GT-DEM + heuristic scene -> manifest
bash scripts/03_scene_train.sh  # auto-download OpenGF (Drive) + train scene model
bash scripts/04_scene_apply.sh  # relabel DEFRA tiles with learned scene
bash scripts/05_stratify.sh     # 25%/type split, 5-10 val/type -> split.json
bash scripts/06_train.sh        # train the DEM-generation GAN
bash scripts/08_fit_threshold.sh   # stage 2: learn per-pixel theta on the frozen DEM (skips if learn_threshold:false)
bash scripts/07_evaluate.sh     # per-scene metrics + DTM-error figures
python scripts/smoke_test.py    # fast self-check (projection + scene repr)

# Steps 03-04 are optional: skip them to use the heuristic scene labels from 02.
```
All knobs live in `configs/defra.yaml`.

## Optimisations
`torch.compile` (generator + discriminator), **bf16** autocast (no GradScaler
needed on Blackwell), `channels_last`, TF32, Adam + cosine `1e-4 -> 1e-5`,
multi-worker `DataLoader` (`pin_memory`, `persistent_workers`, `prefetch`),
and **depth maps cached at preprocess** so the projection runs once, not every
epoch. 96 GB lets you raise `batch_size` well above the paper's 8.

---

## Testing status (be honest about what ran where)

This sandbox has **no GPU, no torch, no S3, no data**. What that means:

| Component | Status |
|---|---|
| Projection Eq. 1 (numpy) | **Tested** — recovers a tilted ground plane to ~2 cm MAE; rides above occluded buildings; normalisation round-trips |
| Heuristic scene classifier | **Tested** — separates metropolis/village/mountain/small-city (S1/S6/S9/S4) on synthetic scenes |
| Learned scene representation (multi-view/multimodal) | **Tested** — correct (V,C,S,S), no NaNs, mountain reads ~20x steeper than flat |
| OpenGF Drive download (gdown) + prime-folder labelling | labelling **tested** on synthetic paths; download/train run on your box |
| Learned scene CNN (TLFNet) train/apply | **`py_compile`-clean**; trains on OpenGF + applies to DEFRA on your GPU box |
| GT-DTM rasteriser | **Tested** — ~3 cm MAE vs known plane |
| Metrics (OA/IoU/RMSE) | **Tested** |
| Tiling + 25 %/type stratified split | **Tested** — 100 % coverage; flat type capped at 25 %; train/val disjoint; ≤10 val/type |
| DTM-error visualisation | **Tested** — renders the sample figure |
| All torch modules | **`py_compile`-clean**; `scripts/smoke_test.py` runs a forward+backward shape check **on your GPU box** |
| DEFRA S3 download / preprocess / train / evaluate | **Not run here** — they need GPU + network + data; run them on the RTX PRO 6000 |

**Faithful-reconstruction caveats.** Generator channel widths (32-64-128-256-512)
and the exact ESIA placement are read from the paper's figures and may need
small adjustment; Adam betas `(0.5, 0.999)` follow the cited pix2pix adversarial
recipe (beta1=0.5 stabilises the hinge GAN; the paper states only "Adam, 1e-4");
the scene classifier is a
heuristic; GT ground/DEM derive from the existing class-2 labels in the EA
data. Expect to tune on real tiles — this is a complete, runnable starting
point, not a pre-trained drop-in.

## Layout
```
e2e_dem_gf/model/   projection, esia, generator, discriminator, losses,
                    threshold_head (extension), e2e_model
e2e_dem_gf/root/    download_defra, copc_io, preprocess, gt_dtm,
                    scene_features, scene_classify, tiling, stratify, dataset
e2e_dem_gf/gf/      infer (tiled inference + seam-free merge + GF)
e2e_dem_gf/viz/     dtm_error (hillshade + height-error, per-scene RMSE bar)
e2e_dem_gf/scene/   representation, model (TLFNet), dataset, labels, train, infer
e2e_dem_gf/utils/   steepness (from your multi_kpconv), metrics
train.py  evaluate.py  configs/defra.yaml  scripts/  tests/
```

Attribution: DEFRA/EA LiDAR © Environment Agency, Open Government Licence v3.
Method after Xu et al. 2026; scenes after OpenGF (Qin et al. 2021). Downloader
and steepness adapted from your `multi_kpconv`.
