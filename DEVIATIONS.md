# Deviations from Xu et al. (TGRS 2026)

Everything not listed here follows the paper exactly (ESIA generator,
discriminator [46], hinge losses Eq.6-7, adaptive lambda Eq.8 with 1e-6 and
clamp [0,3.5], multiscale Charbonnier, Adam 1e-4 -> cosine 1e-5, batch 8,
adversary from step 0, hard GF rule |z-DEM| < theta).

## 1. Domain and ground truth
UK Environment Agency LiDAR replaces OpenGF. GT DTM is a TIN over EA class-2
(ground) points; classification labels are EA's. Scenes are mapped to the
paper's four (Metropolis / Small City / Village / Mountain). Noise-classed
returns are kept as NON-ground rather than discarded. Known consequences,
measured not censored: mislabeled structures (roofs/decks classed ground)
create checkpoint tails -- adjudicated by the recorded rule (earth-connected
causeways = ground; spans over water = bridges, removed) and quantified by
ckpt_tail2_share; any vegetation label carpet is measured by the return-
stratified carpet probe.

## 2. Inputs
in_ch=3: lower-envelope depth + per-cell intensity + return count (paper:
depth only). Voids are nearest-filled in depth, zeroed in radiometry, and
masked everywhere (loss, eval, panels).

## 3. Sampling and budget
Scene-stratified weighted sampler (~25% per scene per epoch). epochs: 150 --
'epochs' are dataset-relative; the paper's TOTAL optimisation budget (~5.7k
steps: 151 tiles x 300 epochs) is passed during epoch 1 here, so nominal-
epoch parity is the least faithful reading. best.pt (macro-OA) is the
stopping rule.

## 4. Training dynamics: conflict-projected generator updates (the ONE
mechanism; adv_grad_surgery: false = exact paper update)
Eq.8 norm-matches the adversarial gradient to the reconstruction gradient,
granting the adversary gradient parity forever; at 530x the paper's budget
the discriminator periodically converts that parity into DEM drift
(observed: flares, then terminal collapse). Fix: asymmetric gradient surgery
(Du et al. 2018; PCGrad, Yu et al. 2020) -- per step, if <g_adv, g_rec> < 0,
subtract the exact projection of g_adv onto g_rec. Sign-triggered,
coefficient-free, automated. Guarantee: the realized update d satisfies
<d, g_rec> >= ||g_rec||^2, so every step descends reconstruction to first
order at any budget; in the paper's regime the projection essentially never
fires (per-epoch rate printed as "proj x%"). REMOVED in favour of this (all
code deleted, 2026-06-05): the adv_rec_guard circuit breaker, the R1
discriminator penalty (r1_gamma/r1_every), and the disc_every knob.

## 5. Learnable per-pixel theta, trained jointly (the paper's future work)
The paper applies a hand-tuned scalar theta to the finished DEM. Extension:
a conv-decoded theta(x,y) field trained by a margin hinge on the labels +
TV smoothness. It now trains JOINTLY with the generator as a DETACHED probe
(residuals against a detached DEM; head fed detached features), so zero
gradient reaches the generator -- DEM training is unchanged -- while
validation OA/mIoU reflect the learned threshold from epoch 1. Disjoint
parameters + Adam make the unit loss weight non-arbitrary. The field's upper bound is
REMOVED (theta = theta_min + softplus; model.theta_max: null): the original
[0.1, 0.9] was imported from the paper's Table-VII SWEEP GRID -- an
evaluation protocol, kept verbatim in 07 -- not a terrain statement. The
hinge is self-limiting (pushed below non-ground residuals wherever
non-ground exists; where none exists, everything is ground and a large
theta is correct), so the per-pixel level is set by the labels with no
ceiling constant; validation prints the field percentiles every epoch. The raw radiometry
channels (intensity, return count) are additionally routed DIRECTLY into
the head (its designed-in extra input): trunk features are curated by the
DEM objective and can discard surface-type distinctions that leave the
surface unchanged, which are precisely the distinctions theta needs
(rocky single-return terrain widens the band; smooth surfaces at the same
slope tighten it). Finally, classification is PER-POINT
(model.point_theta): each return gets theta_i from a small MLP over
[theta_field@xy, the input rasters@xy, the point's own intensity, the
point's own return count] -- the residual enters the loss and the rule,
never the features (a residual-conditioned theta is a self-referential
classifier, not a threshold); the head is identity-initialised on the
field (zero last layer + residual-on-prior form), so classification
equals the field rule at epoch 1 and training learns only justified
per-point deviations -- the field is the spatial
prior, the point head the per-return modulator; a raster field cannot
separate co-located returns at the same height (boulder top vs gorse
sprig), the point's own attributes can. Same per-point hinge, softplus
floor, detached from generator and field; trunk features deliberately
excluded so train and eval classify with identical information on the
seam-free merged grid (feat reaches the decision through the field).
The stage-2
fitter (fit_threshold.py) remains as an optional post-hoc refinement;
07_evaluate still reports the paper-style scalar-theta sweep (Table VII).

## 6. Evaluation (additions; nothing replaced, nothing censored)
Headline: CHECKPOINT RMSE -- DEM sampled at labelled ground points vs
measured z (TIN fabrication cannot touch it) -- with robust med/NMAD/Q95,
tail share |r|>2m, and per-scene splits. Raster RMSE kept as the paper-comp
line, computed over interior-of-coverage pixels (swath-edge ribbon of
extrapolated GT/input excluded; OpenGF tiles are fully covered so this
improves comparability). Ground-support strata (<=1 / 1-4 / 4-16 / >16 m)
reported as found. Return-stratified carpet probe (single- vs multi-return
ground medians). Train-val and theta use bilinear DEM sampling; 07 uses the
paper's integer floor lookup (documented mismatch <= ~0.2 m on steep
slopes; 07 numbers are paper-faithful).

## 7. Engineering (no effect on the science)
Resilient data loader with AIMD worker management; cgroup-aware page-cache
shedding; auto-resume from last.pt and weights-only resume_from; non-finite
loss guards (no-ops in healthy training); memory telemetry on epoch lines.


## Column-attention context on the point head (CHANGES #47)
The per-point threshold head gains an optional cross-attention branch over
each return's cylinder neighbourhood (lateral radius r, unbounded z, <=K
nearest): theta_i = lo + softplus(g(v) + h(context) + softplus^-1(field-lo)).
Rationale: "is this return floating or connected" is a property of the 3-D
column that the rasters destroy; the per-point decision is the one stage
where that information AND per-point supervision coexist (EA labels encode
the bridge convention correctly for the large majority of structures).
Tokens are rotation-invariant [d_lat/r, dz/r, intensity, n_norm] -- geometry
+ radiometry only, never labels or DEM residuals; an empty cylinder is itself
evidence (suspension) carried by the count scalar. h is zero-initialised, so
epoch-1 classification is still exactly the field rule, and validation prints
an in-run ablation (operative vs use_context=False vs field) every epoch --
the before/after measurement is built into the run. Constants: r = 10 m
(= 2*rho, anchored to the paper's rho = 10 px = 5 m projection bandwidth;
results should be insensitive in 1-4*rho) and K = 32, the canonical
ball-query group size (PointNet++ / PointNeXt nsample=32; the Point
Transformer line uses k=16) -- the industry-standard setting, fixed. Eval mirrors training exactly via a scene-level
KD-tree in infer_scene; fit_threshold remains field-only by design.

## Pillar grid encoder variant -- points in, terrain out (CHANGES #48)
configs/defra_pillar.yaml trains the SIGNIFICANT-deviation variant the
write-up will call points-to-terrain: stage (1) of the paper, the fixed
Gaussian-splat projection (Eq. 1), is replaced by a LEARNED projection --
the PillarNeXt grid encoder (Li et al., CVPR 2023, Sec. 3.1: per-point MLP
+ max-pool per pillar -> pseudo image). Stages (2)-(6) are paper-identical:
conv encoder, ESIA, decoder, multiscale Charbonnier vs the reference DEM,
adaptive-lambda patch discriminator, and the plain scalar-theta GF rule
(the learned-theta extensions are OFF in this config; both variants coexist
in one codebase, switched by model.encoder). Rationale: every structure
pathology traced to the input committing "surface = envelope" before the
network sees the column; the learned projection consumes raw returns (xy in
the out grid, z in the raster normalisation, intensity robust-z, n_norm)
with the published 8-dim per-point augmentation -- no hand-designed
statistics -- and an empty pillar is genuinely empty. This is one step past
GrounDiff (arXiv 2511.10391), whose SOTA DTM diffusion is still
DSM-conditioned and names point-based input as future work. pillar_dim=32
(= generator in_ch), pillar_cap=60k points/crop (uniform subsample above).
Augmentation transforms pp_xy in lockstep with rasters and xy_pix (tested).
07 scene-merge for this encoder lands in v1.1 (guarded with a clear error);
validation metrics and render_tile cover the experiment meanwhile.


## Dynamic voxelization -- the cap is gone (CHANGES #49)
The pillar encoder now uses dynamic voxelization (Zhou et al., MVF,
CoRL 2020): every return in the crop is encoded, variable-length per
sample, concatenated flat with a per-sample batch index by pp_collate;
the encoder scatters on global pillar ids. pillar_cap is DELETED -- no
pre-allocated buffer, no stochastic dropout (the 60k cap silently turned
~65% of single-return pillars into false voids on dense 250 m crops),
no padding, and the encoding is deterministic by construction. Memory is
lower than the padded version (points only, ~30 MB/batch at full
density). Constant removed, not tuned.


## Pillar + full learned-theta stack (CHANGES #50, user-ordered)
configs/defra_pillar.yaml now runs the learned pillar projection AND the
complete theta stack (field head, per-point head, column attention,
joint detached probe). The experiment is therefore no longer a
single-variable encoder isolation -- recorded deliberately. Routing: the
generator consumes the pseudo image; the theta-extra route and the
per-point feature builder consume the depth/radiometry RASTERS, which the
dataset still computes as ancillary data (valid radiometry, no longer the
generator's input). D is unconditional and touches neither.


## P2P MeanFlow variant -- points in, POINTS out (CHANGES #52)
configs/defra_p2p.yaml adds a per-point MeanFlow displacement head on top
of the pillar+ESIA conditioning tower. Objective implemented EXACTLY per
the user-supplied paper (OT-MeanFlow3D, arXiv 2509.22592v3): average
velocity u(x_t,r,t), straight path, t,r~U(0,1) r<=t, target
u + (t-r)*sg(JVP) regressed onto v with plain MSE, one-step sampling
x = x1 - u(x1,0,1). The paper's mini-batch OT coupling is for UNPAIRED
sets; our pairing is exact (dz = z - EA TIN at every point, the same
quantity the ckpt metrics audit), so it degenerates to identity --
vertical 1-D transport. dz is learned in the codebase's own units
(2*dz/ztop). In this mode validate's dem_p becomes z - dz_hat, which
makes the ENTIRE metric suite point-based (ckpt RMSE/med/NMAD, GF OA via
|dz_hat| < theta_scalar, per-scene table, curves), the headline adds an
all-points RMSE line, and panels switch to the point-native p2p_val_panel
(no model raster anywhere). Raster losses stay ON as the conditioner's
training signal and the void-fill product. Learned-theta stack OFF
(subsumed by the displacement readout).
