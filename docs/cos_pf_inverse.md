# Potential-field inverse obstacle placement (PF-IP) vs COS — pre-registration and log

Branch `feature/cos-pf-inverse` (worktree `~/robotics/cat-wt-pfgen`). Idea: Gemini Neon, "Variant 1 + regional
counterfactuals" (`~/.local/share/openresearch/files/humanoid-protection/lit-obstacle-fields/gemini_neon_potential_field_idea.md`).
Outputs: `~/nat_data/pfgen/` (sets, runs, figures); report and figures:
`~/.local/share/openresearch/files/humanoid-protection/pf-obstacles/`.
CPU only, no training, no cluster.

## What was built

`cat_mjlab/cos/pf_inverse.py`, one window at a time.

**Inputs.**
- M: G1 qpos [T, 36], 50 Hz, chord frame, floor-levelled.
- D(M): the default walk of COS (`default_motion`, gait bank v1) at 4 gait phases. D* is the phase whose legs match
  M best.
- Every D is levelled to M's foot floor (`foot_floor`).

**Steps.**
1. **Q(M), the lazier counterfactuals.**
   - Global counterfactuals:
     - D0–D3 follow M's path when the path is not a leave-and-return (an ordinary turn is not avoidance).
     - Blends α ∈ {0.5, 0.75}.
   - Regional relaxations, each keeping the rest of M:
     - (a) **upright**: D*'s pelvis height, tilt, waist roll/pitch and legs.
     - (b, c) **arm_L / arm_R**: the arm goes to its own joint-wise median pose in the window.
     - (d) **yaw**: torso back to the local path heading plus the person's own median offset. Only where the
       turn-away is 25°–110°.
     - (e) **feet**: the swing foot is lowered geometrically to 10 cm above the floor (foot, plus 0.7 of the shank
       and 0.3 of the thigh).
     - (f) **lateral**: y goes back to the chord, only for leave-and-return paths.
   - Each counterfactual records its region, `dev`, `e` and significance:
     - `dev`: the largest displacement of its relaxed parts, over frames that move > 10 cm. The 15 frames at each
       window edge are excluded.
     - `e`: how far the relaxed parts poke out of M's swept body (5 cm voxels, 25 Hz).
     - Significant if `dev ≥ 0.10` and `e ≥ e_min[region]`.
2. **Conflict volume.**
   - B_q = voxels inside the relaxed parts of q (≤ −1 cm), at least 7.5 cm (margin + h/2) from M's swept body, and
     within 30 cm of M's deviated parts.
   - A[q, v] = 1 for v ∈ B_q.
3. **Stage 1: sparse field.**
   - Problem: min c·w + μ/2‖w‖² s.t. A w ≥ 1, w ≥ 0, over significant q with a non-empty B_q.
   - Solved in its dual with L-BFGS-B: w = max(0, (Aᵀλ − c)/μ).
   - Cost c = 1 + 0.2 · (distance beyond the allowed band per 10 cm) + 2 · (voxel can neither stand nor hang).
   - Field: Φ(x) = Σ w φ(|x − v|) with φ(u) = max(0, ρ − u)³/3 and ρ = 0.30 m. The push is −∇Φ.
4. **Stage 2: boxes.**
   - Connected components of candidate voxels; each significant q is assigned to the blob that covers it best.
   - Compact seed around the highest-weight voxel, with a 4 cm fallback cube at the deepest voxel.
   - Yaw ∈ {0, local path heading}. Topology: grounded block, or overhead slab with posts.
   - Shrink-to-clear against M upsampled to 100 Hz (exact proxy geometry), then grow each face outward by ≤ 0.6 m
     while M stays clear.
   - Posts are extended until they clear M. At most 3 main boxes, thickness ≥ 4 cm, no overlaps.
5. **Selection.**
   - EMPTY: no significant q.
   - REJECT: unexplained-deviation share u > 0.5. A q with an empty B_q counts as unexplained, weighted by its
     `dev`.
   - FAIL: explainable, but no box set passes `synth.verify` at 100 Hz, or u_final > 0.5.
   - SCENE: otherwise.

`evaluate_scene` scores any box set (old COS or new) on the same counterfactuals. `scripts/pf_run.py` runs a window
set: the new generator, plus up to 6 cleaned v3B old scenes per COS window, scored with the old scene's stored D.
`scripts/pf_report.py` computes the metrics. `scripts/pf_viz.py` makes the figures.

### Differences from Neon's plan (decided on the tuning set; reasons in the tuning log)

- **Arm relaxation targets the person's own median arm**, not D's arm. Cross-person arm-swing style made 16/16
  straight walks look "explainable".
- **Yaw keeps the person's own torso-vs-path offset** and has a 25° dead zone.
- **Feet use geometric lowering of M's own swing foot.** Swapping in D's leg mixes gait phases.
- **The globals (D, blends) and `upright` are judged on trunk + head only.** Feet and arms have their own
  relaxations; a box that only explains gait-style differences of feet or arms is not wanted.
- **Noise threshold = per-region excursion `e_min`**, calibrated on the 16 tuning straight walks: max over walks
  + 1 cm, with a floor of 8 cm (5 cm margin + 3 cm penetration).
- **Stage 1 is an elastic-net set cover solved in the dual**, not LASSO/LP. The small L2 spreads weight over
  equivalent voxels, which makes the field picture readable.
- **No separate table template.** A low overhead slab with posts is a table.
- **No 2–3 alternative scenes per window yet.**
- **Walls/bars grow by at most 0.6 m per face**, not always across the whole corridor.
- **Ordinary turns are handled by letting D follow M's path.** Only leave-and-return paths get a `lateral`
  relaxation.

## Data (no test take; `scripts/pf_sets.py`)

**Split rule:** sha1(take) % 100, where < 10 is test and < 15 is val. The take name drops the `__rN` suffix. Takes
listed in test-200 are excluded explicitly. The tuning and comparison takes are disjoint (asserted).

**tune** — 62 TRAIN windows. This is the only data used to choose anything:
- COS families: arms_raised 6, high_step 4, crawl 1, duck 4, detour 4, sideways 4, arms_in 4, arms_tucked 4,
  multi 3.
- Straight walks 16.
- No-event 8.
- Gesture 4.

**compare** — 312 windows, val takes first, topped up with train:
- **cos: 149 windows with cleaned old (v3B) scenes.**
  - arms_raised 40, high_step 28 (all available), crawl 7 (all), duck 16, detour 16, sideways 10, arms_in 12,
    arms_tucked 12, multi 8.
  - Each window is scored against up to 6 of its old scenes.
- **noevent: 100 windows.**
  - 5 s windows of clean clips where the old pipeline placed nothing (no clean event within ±1 s).
  - M deviates from D: p90 over frames of the largest primitive displacement from D* ≥ 0.20 m.
  - As built, this selection score uses an unlevelled D. It is generator-independent, but D sits 5–7 cm low, so it
    over-states vertical deviation.
- **walk: 50** v3B straight walks.
- **gesture: 13** walking clips named as gestures (wave, phone, drink, ...).
  - Only 13 exist in train+val after the gates, not ~30.

## Frozen hyper-parameters (`pf_inverse.HP`, commit of this file)

- `tau_dev = 0.10`
- `e_min`:
  - D 0.23, blend50 0.18, blend75 0.10, upright 0.13;
  - arm_L 0.15, arm_R 0.15, yaw 0.15;
  - feet 0.08, lateral 0.24.
- `eps_in = 0.01`, `d_allow = 0.075`, `rho_loc = rho = 0.30`.
- `mu = 0.20`, `lam_far = 0.2`, `lam_float = 2.0`, `u_max = 0.5`.
- `grow_max = 0.60`, `max_boxes = 3`, `min_thick = 0.04`, `clear_target = 0.055`, `seed_reach = 0.15`.
- `pen_block = 0.03`, `max_yaw_relax = 110°`, `arm_mode = "median"`.
- Seeds are deterministic per window: md5(window id).

## Tuning log (train tuning set only; `~/nat_data/pfgen/runs/tune*`)

**tune0–tune2: straight walks produced significant counterfactuals (e up to 0.35 m).** Causes:
- D was not levelled (5–7 cm low);
- deviations at the window edges;
- D-leg swap in the feet relaxation;
- cross-person arm-swing style.

Fixed by:
- levelling D;
- the 15-frame edge trim;
- geometric feet;
- trunk + head parts for the globals;
- the own-median arm;
- the own-offset yaw with a dead zone.

Then calibrated `e_min` on the walks.

**tune3–tune5: Stage 1 explained gait noise.** A duck got a floor slab instead of a beam. Fixed with part masks
plus masks of the frames that deviate.

**Stage 2 FAILs.**
- Single-voxel components at the allowed boundary: fixed with blobs, compact seeds, the fallback cube and an adaptive
  shrink step.
- 100 Hz verify missed by about 1 cm: fixed by fitting against upsampled M.
- Posts hitting M: fixed by extending the slab.

**`eps_in = 0.03` was tried and reverted.** It erased thin feet conflicts and high_step went EMPTY.

**tune7 = the frozen settings.**
- cos: 21 SCENE / 10 EMPTY / 3 FAIL.
- walks: 16/16 EMPTY (by construction of `e_min`).
- noevent: 6/8 SCENE.
- gesture: 3/4 SCENE.

**tune8_dmean: tested the arm relaxation to D*'s cycle-mean arm** instead of the own median. A raise held for most of
the window is its own median and is never relaxed.
- Walks: arm excursion up to 0.26 m, and 3/16 walks got scenes.
- arms_raised: arm excursions 0.13–0.25 m, overlapping the walks.
- The own-median mode gives ≤ 0.14 m for both walks and arms_raised.

Neither mode separates the v3B arms_raised windows from straight walking. Kept `median`.

**tune9_frozen: the frozen code**, adding the diagnostics `block_any` and `pf_vs_oldD`. Generation is identical to
tune7.

**Main tuning numbers (cos windows with ≥ 1 significant counterfactual, n = 24)**

Regional block rate:

| | rate |
|---|---|
| new | 87% |
| old, mean over its scenes | 42% |
| old, best scene | 58% |

Other tuning numbers:
- new scenes stop old's own D (Eq. 3 with old D): 71%;
- old scenes stop new's D* (Eq. 3, mean over scenes): 95%;
- distance from the deviating part to the nearest box: new 0.06 m vs old 0.22 m;
- raised hand to box: new 0.23 m (n = 8) vs old 0.28 m (n = 14);
- arms_raised: 1/6 SCENE, 4/6 EMPTY;
- arm-down relaxation stopped by any old arms_raised scene: 10% (mean) / 20% (best), n = 5.

## Metrics (`scripts/pf_report.py`)

CIs are 95% percentile bootstrap over takes (2000 resamples).

**Validity**
- Eq. 1: M ≥ 5 cm clear at 100 Hz, all boxes.
- Eq. 3 with ok_pen: the scene's own D penetrates a main box by > 3 cm. Old uses its stored D; new uses D*.
- Eq. 2: a main box within 25 cm of M.
- Plausibility: supported, thickness ≥ 4 cm, no overlaps.
- Boxes per scene.

**Explanation (main metric)**
- Share of a window's significant counterfactuals whose relaxed body penetrates an obstacle box by > 3 cm.
- Reported per family and per region.
- new = 0 when it produced no scene.
- old = mean over the window's old scenes, and best scene.
- **This is circular for the new generator**, which was fitted to these counterfactuals.

**Non-circular checks**
- Eq. 3 of new scenes with OLD's stored D.
- Eq. 3 of old scenes with new's D*.
- arm_any: on arms families, the arm-down relaxation (significant or not) blocked.
- Proximity of the deviating part, and of the raised hand, to the nearest main box.
- Push alignment: the cosine between the box-field push and M − q on the deviating parts, and the share of deviating
  parts that feel any push.
- Hand-check of renders.

**Coverage**
- No-event windows: SCENE share.
- 20 renders hand-labelled avoidance-like / turn / gesture / style by me. Single rater, not blind to the generator.

**Negative controls**
- Walks: EMPTY share.
- Gestures: REJECT share and no-scene share.

**Runtime**
- Generation seconds per window, 1 CPU thread per window, 12 windows in parallel.

## Predictions (made from the tuning set, before the comparison run)

- **P1 (explanation, circular).**
  - cos block rate: new ≥ 75%, old best ≤ 65%.
  - The paired difference new − old_best is > 0, with a CI that excludes 0.
- **P2.** New scenes stop old's stored D (Eq. 3 ok_pen) in ≥ 60% of new cos scenes.
- **P3.** Old scenes stop new's D* in ≥ 85% (mean over scenes). On the whole-body default walk the two generators
  agree; the difference is in the regional relaxations.
- **P4.** Proximity of the deviating part: new ≤ 0.10 m, old ≥ 0.15 m.
- **P5 (arms_raised).**
  - New gives a SCENE on ≤ 40% of arms_raised windows. Most are EMPTY, because the arm excursions sit inside
    walking noise.
  - Old arms_raised scenes stop the arm-down relaxation in ≤ 30% of windows (best scene).
  - In other words, old arms_raised scenes are explained by the whole-body D difference, not by the arm.
- **P6.** No-event coverage: new SCENE on 50–85% of windows.
- **P7.** Walks EMPTY: 75–95%. The `e_min` values are the max over only 16 walks, so held-out walks will exceed one
  of 9 thresholds now and then. **F2 may fail.**
- **P8.** Gestures: REJECT ≈ 0%, and most get a scene. **This negative control is expected to fail.** The REJECT
  rule almost never fires because B_q is rarely empty.
- **P9.** New scenes: valid ≥ 95%.
- **P10.** Runtime: mean ≤ 20 s, max ≤ 120 s per window on one CPU thread.

## Falsifiers (Neon's, fixed before the run)

- **F1 arms_raised.** More than 30% of new arms_raised scenes have the raised hand > 25 cm from the nearest main box
  → FAIL. With fewer than 5 such scenes, it is reported as untestable, and the EMPTY share is reported next to it.
- **F2 walks.** EMPTY share < 90% → FAIL.
- **F3 explainable.** Among explainable windows (SCENE + FAIL), more than 25% without a verified, valid scene →
  FAIL.

## Comparison results (2026-12-02 23:00, frozen generator, `~/nat_data/pfgen/runs/compare`, 312 windows, 0 errors, 287 s)

Full report with figures: `~/.local/share/openresearch/files/humanoid-protection/pf-obstacles/README.md`
(`metrics.json` / `metrics.csv`). 95% take-clustered bootstrap CIs.

**Falsifiers**

| | result | verdict |
|---|---|---|
| F1 arms_raised | 8/26 = 30.8% of new scenes have the hand > 25 cm from the box | **FAIL** |
| F2 walks | 40/50 = 80% [69, 91] EMPTY | **FAIL** |
| F3 explainable windows | 24/162 = 14.8% without a verified scene | pass |

**Predictions**

| | result | held? |
|---|---|---|
| P1 | block new 81% [74, 88] vs old best 58% [51, 65], paired +23 pp [12, 34] | yes |
| P2 | new scenes stop old's D 74% [65, 82] | yes |
| P3 | old scenes stop new's D* 96% [94, 98] | yes |
| P4 | proximity new 6.9 cm [6.1, 8.2] vs old 19.4 cm [17.2, 21.7] | yes |
| P5 | new SCENE on 65% of arms_raised (predicted ≤ 40%); old arm-down blocked 14% (best) | no / yes |
| P6 | no-event SCENE 30% (predicted 50–85%) | no |
| P7 | walks EMPTY 80% | yes |
| P8 | gestures REJECT 0/13, 8 SCENE | yes (the negative control fails, as predicted) |
| P9 | valid 100% | yes |
| P10 | runtime mean 12.9 s, max 71.6 s | yes |

Per family, new is ahead on arms_raised, high_step and sideways. Old is ahead on duck (55 vs 76; 7/16 ducks FAIL),
crawl and multi. The raised hand → box distance is a tie (23.0 vs 22.7 cm).

**Hand check: 20 of the 30 no-event scenes.**
- Motion: 2 avoidance-like, 9 turns, 5 gestures, 4 style.
- Box plausible: 2 yes, 2 partly, 16 no.

**Post-hoc (not pre-registered):**
- F2 breakdown: 4 of the 10 walk false positives have stylized names. Plain-named walks are 33/39 = 85% EMPTY.
- Duck FAILs: the support placement in `posts_for` failed. The variant `edge_support=True` (a wall-panel support at
  one slab edge) changes the results on the same windows as follows. Generation is otherwise unchanged, and the
  default stays False.
  - F3 share: 1.2%.
  - Duck block rate: 99%.
  - All COS windows block rate: 96%.
  - F1: 28.6%.
  - F2: still 80%.
  - Run `~/nat_data/pfgen/runs/compare_posthoc_edge`.
