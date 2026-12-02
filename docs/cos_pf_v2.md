# PF v2: the potential-field obstacle generator as Neon specified it

Branch `feature/cos-pf-v2` (from `53c84df`; v1 on `feature/cos-pf-inverse` stays frozen). Worktree
`~/robotics/cat-wt-pfgen`. Code: `cat_mjlab/pfv2/`. Data: `~/nat_data/pfgen/v2/`. CPU only.

**Authoritative sources.** Where the two disagree, the review wins.
- `lit-obstacle-fields/gemini_neon_potential_field_idea.md`: §1.1, §1.2 (F2, F3), §1.3, §4, §5 (V1–V2), §6.
- `pf-obstacles/neon_review_of_results.md`: §1g, Fixes 1–5, §4.

Both are in the project artifacts.

**Work order** (parent, 2026-12-03):
1. Step 0 and Fix 1.
2. The Stage-2 box optimizer, with supports, the clearance barrier and the exact 100 Hz verify.
3. SVGD and the F2 KKT residual, last.

No tuning, held-out evaluation or cluster use before CHECKPOINT A.

**Status: CHECKPOINT A** — see [Checkpoint A](#checkpoint-a) at the end.

## Pipeline of one window (`cat_mjlab/pfv2/run.py: run_window`)

The solver sees only M: G1 qpos [T, 36], 50 Hz, in the chord frame, C0-levelled so that the p5 lowest foot point is at
−1 cm. It gets no family, event or clip-name label.

**A. Default motion** (`motion.py`)
- `v_path = (1/(T·dt)) Σ‖p_{t+1} − p_t‖`.
- The cycle is a random one of the 5 gait_bank_v2 cycles nearest in path speed. Cycles from the window's own take
  are never used.
- p̄* is the review's Fix-2 elastic path: an exact equality-constrained sparse QP. Endpoints and end-tangent
  directions are fixed, and the tangents come from Savitzky–Golay.
- D_geo walks the cycle along p̄* at 4 phases {0, .25, .5, .75}, with heading = p̄* tangent.
- Each D is aligned vertically to M by the median stance-foot sole height.
- D* is the phase whose leg joints match M best.

**B. Counterfactuals Q(M)** (`cf.py`, module docstring has the details)
- D0–D3, and blends (1−α)·D_k + α·M for α ∈ {0.6, 0.8} at each phase. These are phase-averaged (weight 1/4 each).
- upright: head/trunk plus knee.
- arm_L / arm_R: the multi-subject neutral arm, i.e. the gait_bank_v2 ensemble mean.
- feet: swing-foot IK.
- yaw: anticipatory-lead crab angle, τ ∈ [−0.2, 0.6] s, interior frames only, speed > 0.25 m/s,
  α ∈ [35°, 110°], no self-median. θ_path comes from Savitzky–Golay and θ_torso from the torso_link xmat.
- lateral: root xy → p̄*.
- Every q carries its relaxed-part / frame mask: displacement ≥ 10 cm, window edges excluded, dilated ±2 frames.

**C. Significance** (`sig.py`)
- S_q = mean over the top 0.3 s of max_{v ∈ inside_t} d_M(v), on 5 cm voxels.
- Arms use the Mahalanobis distance of (z_hand − z_pelvis, y_hand in the torso frame) to the walking null.
- p-values are empirical, with a GPD tail above the null's 90th percentile, and Holm–Bonferroni at α = 0.05.
- Arms additionally need core occupancy: ≥ 50 % of 64 bank neutral-arm cycles.

**D–F. Differentiable setup and losses** (`geom.py`, `kkt.py`, `objective.py`)
- Exact box SDF; s_{s,k} = d_k(p_s) − r_s for the 2 hand spheres and the 22 capsules.
- Separating-axis value for the 11 body boxes (approved interpretation, below).
- φ(u) = ⅓ max(0, ρ−u)³.
- Body-space J0 over 57 body points, with τ_a = √(R/Q) = 0.4 s.
- Losses:
  - Fix-4 NLL Σ_q w_q softplus(β[Φ_mask(M) − Φ_mask(q) + Δ_q]) is minimized.
  - The F3 NLL is reported.

**G. Stage 1** (`stage1.py`)
- 10 cm grid; V_Δ = Swept(Q_sig) \ (Swept(M) ⊕ B_m).
- Convex problem in w ≥ 0, solved with L-BFGS-B (gtol 1e-10). Each window logs its projected-gradient norm.
- Active voxels (w > 0.05·max w) → 26-connected components → at most 3 initial boxes.

**H. Stage 2** (`stage2.py`)
- 8 restarts: each component under each support topology, plus jitters, plus the symmetric two-wall gap when yaw is
  significant.
- Batched Adam for 200 steps.
- Four gravity-supported primitives:
  - grounded block / wall;
  - 2-post bridge (slab depth ≤ 20 cm, z0 lift ≤ 15 cm);
  - 4-leg table;
  - cantilever (wall ≥ 1 m, aspect ≤ 0.8).
- Objective terms:
  - Fix-4 NLL;
  - γ_D [δ − pen_D]₊ phase-averaged;
  - λ0·K;
  - λ_phys·R_phys (4 cm minimum thickness, sin²2ψ, height / aspect bounds, non-overlap including supports);
  - λ_sup·C_sup;
  - barrier γ Σ [m_target + ε − s]₊², ε = 5 mm.
- Schedule: ρ 0.60 → 0.25; along-path parameters frozen for the first 30 % of steps; weights sharpened (τ 1 → 0.05),
  then binarised.
- Finalisation:
  - COS room walls;
  - corridor sealing;
  - COS distractors;
  - exact 100 Hz synth.verify, with a face-normal shrink for violations < 1 cm and a reject below 4 cm thickness;
  - the explanation re-checked on the final boxes (parent condition Q1a).

**J. Explanation and REJECT** (`explain.py`)
- Per significant q: pen_q at 100 Hz on its mask against the MAIN boxes. A q is blocked if pen_q > 3 cm.
- REJECT (distinct from FAIL = no verified restart) when any of these holds:
  - coverage c̄ < 0.65 (τ_a = 0.4 s);
  - alignment < 0.20;
  - R²_KKT < 0.25 (once F2 is wired).
- Thresholds are the spec defaults until calibration on TRAIN.

## Interpretations approved by the parent (2026-12-03)

| # | point | choice | reason | conditions |
|---|---|---|---|---|
| Q1 | barrier frame rate | barrier and Φ sums on 25 Hz optimisation frames; exact 100 Hz verify afterwards with a face-normal shrink for violations < 1 cm | idea doc §1.3 describes exactly this; the 100 Hz constraint of Fix 4 holds for every emitted scene because the post-check is hard | (a) after a shrink, re-evaluate the NLL gain and block test on the shrunk boxes and reject if it no longer explains (`run.py`, `nll_gain` / `explains`); (b) per-window shrink log (`rec["shrink"]`); (c) on the tuning set, > 5 % shrinks or > 2 % verify rejects → re-optimise those windows with a 100 Hz barrier and report both |
| Q2 | 11 body boxes | separating-axis value (= `collision.box_box_separation`, the verifier's geometry) in both barrier and Φ | optimiser and verifier cannot disagree; idea doc §1.1 allows the 35 proxy primitives | unit check: SAT = exact distance for face-separated pairs; on 5 real windows report the edge–edge axis share and the SAT-vs-exact gap (`scripts/pfv2_sat_audit.py`); tell the parent if gap > 2 cm on > 10 % of active pairs |
| Q3 | C_sup | summed support-box volume / 2.5e-3 m³ (a 5 × 5 × 100 cm post) | the docs name C_sup without defining it; a box count would double-count λ0·K | λ_sup tuned on TRAIN only with the other weights |
| — | J0 space | body-space J0 (57 points) | the idea doc allows it: "or equivalently body-space J0" | — |
| — | gait_bank_v2 | v1 selection rule + Fix-1 QC as a pass condition, TRAIN takes only | — | — |

## Step 0: audit of the old COS gait bank (`scripts/pfv2_gait_audit.py`)

Data: `~/nat_data/pfgen/v2/audit/` (`cycle_qc.json`, `scenes_audit.jsonl`, `summary.json`).

**Fix-1 QC of the 124 gait_bank_v1 cycles.**
- 67 pass.
- Gross failures: #95 (closure 14 cm), #91 (8 cm), #24 (5.5 cm).
- Marginal failures carry most scenes: #90 and #19, closure 2.1–2.2 cm.
- Gross means closure > 5 cm, ptp z > 10 cm, stance variation > 6 cm, or top_body outside [1.15, 1.45] m. Marginal
  means the cycle fails the QC within those bounds.

**Census.**

| set | windows | scenes | scenes on QC-failing cycles | windows on QC-failing cycles |
|---|---|---|---|---|
| scenes_v2 (cluster training set) | 3,694 | 28,338 | 16,058 (57 %) | 2,135 |
| v3B | 1,241 | 7,681 | 4,557 (59 %) | 747 |

**Eq. 3 re-check.**
- The old D of each window is replayed exactly: same rng and phase, max error 3e-6 m.
- Each verified scene is then re-verified (synth.verify, 100 Hz, penetration ≥ 3 cm) with D rebuilt from the clean
  bank (the 67 passing cycles) in three ways:
  - **replay**: the same rng state picks from the clean bank;
  - **all 5**: fails with every one of the 5 speed-nearest clean cycles;
  - **any of 5**: fails with at least one of them.
- Control: 600 windows whose old cycle passes the QC, re-picked from the clean bank without their own cycle.

| set | group | verified scenes | fail, replay | fail, all 5 | fail, any of 5 |
|---|---|---|---|---|---|
| scenes_v2 | on failing cycles | 15,674 | 7,541 (48 %) | 3,467 (22 %) | 12,481 (80 %) |
| scenes_v2 | control | 3,382 | 867 (26 %) | 197 (6 %) | 2,315 (68 %) |
| v3B | on failing cycles | 4,557 | 2,124 (47 %) | 833 (18 %) | 3,592 (79 %) |
| v3B | control | 893 | 228 (26 %) | 43 (5 %) | 647 (72 %) |

**Reading.**
- Scenes built on QC-failing cycles fail Eq. 3 under a clean D about twice as often as controls: 48 % vs 26 % on
  replay, 22 % vs 6 % with all 5.
- Single-D Eq. 3 is fragile to the choice of cycle even for good cycles: 68–72 % of control scenes fail with at least
  one of 5 nearby clean cycles. This supports v2's phase-averaged D, blends and the walking null over a single-D check.
- By cycle, pooled over both sets:
  - the 5 gross cycles carry 4,833 verified scenes (1,817 fail on replay);
  - the 52 marginal cycles carry 15,398 (7,848 fail on replay);
  - #90 (closure 2.1 cm, otherwise clean) alone carries 6,190 scenes, and 77 % of them fail on replay.
- The marginal cycles matter more than the gross ones.

## gait_bank_v2 and the walking null (`scripts/pfv2_build.py`)

**gait_bank_v2** (`~/nat_data/pfgen/v2/gait_bank_v2.pkl`, report `gait_bank_v2.json`)
- Built from 17,873 TRAIN library clips: 3,179 candidate cycles by the v1 rules, of which 1,196 pass the Fix-1 QC.
- Failures by reason: stance variation 1,861, closure 329, ptp z 146, top_body 103.
- Kept: the first 600 passing cycles in v1's shuffled order, from 566 distinct takes.
  - Sources: phuma 341, amass 149, ember 105, lafan1 5.
  - Path speed: 0.34–1.68 m/s, median 0.85 m/s.
- v1 is untouched.

**Walking null** (`~/nat_data/pfgen/v2/null.json`, windows in `null_walks/`)
- 234 straight TRAIN walk windows from 210 takes:
  - clip name contains "walk" and not turn|circle|backward|shuffle|moonwalk;
  - ≥ 95 % walking frames;
  - heading range ≤ 30° (the gait bank's straightness rule);
  - lateral deviation ≤ 15 cm;
  - path/chord ≤ 1.05;
  - lengths drawn from the TRAIN scenes_v2 distribution;
  - a second, non-overlapping window from 24 takes, to pass 200.
- 19 windows (10 % of takes, chosen by take hash) are held out for unit check (c). The null uses the other 215.
- Null statistics per type:

| type | windows with S > 0 | p95 of S | GPD tail |
|---|---|---|---|
| D | 166/215 | 0.124 m | yes |
| upright | 76 | 0.079 m | yes |
| lateral | 60 | 0.101 m | yes |
| blend60 | 8 | 0 | no |
| blend80 | 0 | 0 | no |
| feet | 2 | 0 | no |
| yaw | 3 | 0 | no |
| arm_L / arm_R (Mahalanobis) | 215 | 3.99 / 3.86 | yes |

Caveat for tuning: for blend80, feet and yaw the null is almost all zeros. Any positive S then gets the minimum
empirical p = 1/216, which passes Holm at its 2nd–3rd rank. These types are significant on any excursion at all.

## Step 1: unit checks (`scripts/pfv2_unit.py`)

**Setup.**
- Synthetic windows are built from gait_bank_v2 cycles, TRAIN takes only:
  - (a), (b), (e): `phuma__humanml__008625`;
  - (c), (d): `ember__WEIZMANN__69__Fast_StraightLong31…`.
- The default cycle of a window is never taken from its own take.
- (a) beam duck: M is the forward optimal-control solution of the same J0 + Φ (`synth_cases.forward_solve_cont`).
  - The beam is lowered from 1.50 m to 1.05 m in 5 cm steps, root xy frozen in phase 1, then a full solve.
  - True beam: x 2.35–2.65 m, bottom 1.05 m, 2 posts.
  - Result: top of body 0.955 m, clearance 5.5 cm at 100 Hz, peak forward speed 3.06 m/s (see the Q1 note).
- (b) pillar detour: true pillar 30 × 30 × 150 cm at x = 2.5, y = 0; M is a 0.6 m lateral bulge around it.
- (c) synthetic straight walk, plus the 10 held-out real TRAIN walks (not in the null).
- (d) clap superimposed on a straight walk.
- (e) true vs perturbed boxes (±z, ±x, ±y, depth / half-size scaling, none) on the M of (a) and (b).
  - Rows count only when M stays clear of the box (m_clear ≥ 0).

**Hyper-parameters.** Spec defaults, untuned: η1 1.0, λ1 0.02, λ_bend 0.3, η_kkt 0.1, λ_sup 2.5e-3, γ 1e4, γ_D 10,
λ0 0.10, 200 steps × 8 restarts.

**Configurations.**
- **spec**: everything on (F2 in Stage 1 and the small η_kkt term in Stage 2; R²_KKT in REJECT); PF-MAP.
- **lean**: F2 off. A diagnostic, not a spec variant.
- **svgd**: spec + Variant 2 (P = 6).

Results: `~/nat_data/pfgen/v2/unit_{spec,lean,svgd}/results.json`, with case (d) rerun in `unit_*_d/` after the
empty-θ* fix below. Renders: `unit_*.png`.

| case | rule | spec | lean | svgd |
|---|---|---|---|---|
| (a) beam duck | one overhead slab at the right height | REJECT; **2** overhead bridges, bottoms 1.17 / 1.15 m, both inside the true x range → geometric **fail** | REJECT; **1** bridge, bottom 1.137 m (8.7 cm high), x overlaps → geometric **pass** | REJECT; 2 cantilevers → geometric **fail** |
| (b) pillar detour | box on the path | REJECT; 1 grounded box on the line (x 2.37–2.67, y −1.52…0.06, sealed to the side wall) → geometric **pass** | REJECT; 2 thin posts on the line → geometric **pass** | REJECT; grounded box on the line → geometric **pass** |
| (c) synthetic straight walk | EMPTY | EMPTY | EMPTY | EMPTY |
| (c) 10 held-out real TRAIN walks | EMPTY | **10/10** EMPTY | **10/10** EMPTY | not run (EMPTY is decided before Stage 2) |
| (d) arm clap | REJECT | REJECT (θ* = ∅) | REJECT (c̄ 0.21) | REJECT (θ* = ∅; FAIL before the fix) |
| (e) beam: truth beats perturbed | KKT and NLL | KKT ✓, R² ✓; Fix-4 ✗ (z + 5 cm: 16.919 vs 16.933), F3 ✗ | same rows (e is mode-independent) | — |
| (e) pillar: truth beats perturbed | KKT and NLL | Fix-4 ✓, F3 ✓; KKT ✗ (half × 0.6: 1.003 vs 1.061; none = 1.000) | same | — |

The rule says (a) and (b) should end in an OK scene. No configuration does: every (a) and (b) result is REJECT.
The table therefore scores (a) and (b) geometrically.

**The truth itself is REJECTed under the default thresholds.** It is put through the same explanation test:

| true scene | c̄ (all significant q) | c̄ (blocked q only) | align | R²_KKT | verdict |
|---|---|---|---|---|---|
| beam (a) | 0.80 | 1.00 | 0.74 | 0.023 | REJECT, on R² only |
| pillar (b) | 0.18 | 0.54 | 0.82 | 0.0001 | REJECT, on coverage and R² |

So the outcome part of the unit rule cannot pass until spec J's calibration step, which is after checkpoint A.
The reasons are below.

### Findings at checkpoint A

1. **R²_KKT is about 0 everywhere, the truth included.**
   - Values: true beam 0.023, true pillar 0.0001, MAP scenes 0.000–0.012.
   - At the Stage-1 optimum the normalised KKT residual is above 1: 1.51 (a), 1.71 (b), 1.55 (d). So the
     voxel forces the NLL asks for make the KKT fit worse than no force at all.
   - In (e)-pillar, "no box" has the lowest KKT residual (1.000).
   - Inference: r0 = ∇J0(M) is dominated by the default-motion mismatch along the whole window, because D* is a
     different person's cycle. The obstacle force explains a tiny share of it.
   - With R²_min = 0.25 the R² leg REJECTs every window.
   - Question for Neon / the parent: should R²_KKT be computed on the frames and DOFs of the significant
     counterfactuals' masks (a local residual) instead of the whole window? That would be a change to the spec, so
     I have not made it.
2. **Coverage of the true pillar is low because D is not blocked.**
   - λ_bend = 0.3 cuts the 0.6 m bulge only to 0.335 m, so D_geo on p̄* walks beside the pillar.
   - Also significant: D0–D3, blend60 (only through the near-degenerate null, 8/215 non-zero) and lateral. The pillar
     blocks only lateral (c = 0.54).
   - λ_bend is a free parameter in Fix 2 and is tuned after checkpoint A.
   - c̄ is computed over all significant q; the review does not define it further. Both values are reported.
3. **Degenerate nulls** (see the null section). blend80, feet and yaw have no null spread (0, 2 and 3 non-zero
   values of 215); blend60 has 8. Any positive S passes Holm. Needs a decision before tuning.
4. **NLL alone does not pin the beam height to ±5 cm.**
   - Fix-4 prefers the beam 5 cm higher by 0.014 nats; m_clear is 10.4 cm vs 5.5 cm for the truth.
   - The KKT residual and R² do pick the truth (0.979 / 0.023 best).
   - In Stage 2 the m_target barrier is what sets the height.
5. **Stage 1 splits the beam when F2 is on.**
   - spec / svgd: 2 components → 2 overhead structures; lean: one.
   - Untuned η1 / λ1; a tuning item.
6. **SVGD diversity.**
   - (a): 1 verified particle of 6 (spec I asks for 3–6 distinct verified scenes).
   - (b): 3 distinct grounded scenes. All REJECT for the reasons above.
7. **Q1 signal from the synthetic duck.**
   - In spec, 2 of 8 restarts were rejected by the 100 Hz verify (max violation 18 cm).
   - The forward-solve M peaks at 3.06 m/s, i.e. 12 cm per 25 Hz frame, so a thin slab can sit between
     optimisation frames.
   - No MAP scene needed a shrink.
   - Condition Q1(c) is measured on the tuning set as agreed.
8. **Real windows.**
   - The 5 TRAIN COS windows of the SAT audit (duck, detour, sideways, arms_raised, high_step; not an evaluation)
     all end REJECT under the default thresholds; 3 of them with θ* = ∅.
   - This is consistent with findings 1–3.

### Bugs found and fixed during step 1 (before the final runs above)

- Adam's per-group learning rates were scale-invariant, so every parameter moved about 1 unit per step.
  - Now `stage2.GroupAdam` multiplies the update, not the gradient.
  - Every earlier Stage-2 debug result is void.
- The barrier was weighted by the structure weight w, so switching a structure off removed its clearance cost and
  restarts collapsed to "all off". It is now unweighted, as in idea §1.3.
- The overhead classification used all frames near a component; it now uses the footprint column.
- `shrink_verify` swapped the box and primitive indices.
- KKTTerm raised an error under `no_grad`.
- θ* = ∅ was dropped from the MAP, which gave FAIL instead of REJECT (conformance J2b).
- The forward duck jumped through the beam (local minimum). Fixed with continuation plus a frozen root xy in phase 1.

## Conformance table (`scripts/pfv2_conformance.py`, generated; file:line resolved live)

Each spec item, the code that implements it, and the check that shows it works. "done" means implemented as
specified; how the item behaves on the unit cases is in the findings above. Self-check items come from
`~/nat_data/pfgen/v2/selfcheck.json` (11/11 PASS on the final code).

| id | spec item | code | check | status |
|---|---|---|---|---|
| A1 | C0-levelled windows; solver gets no family / events labels | cat_mjlab/pfv2/run.py:130<br>scripts/pfv2_build.py:131 | run_window(ctx, M, wid, take) has no label argument; unit (a)-(d) windows carry none | done |
| A2 | gait_bank_v2.pkl with Fix-1 QC (closure <= 2 cm, ptp z <= 8 cm, stance var <= 3 cm, top_body in [1.22, 1.38] m); v1 untouched | cat_mjlab/pfv2/motion.py:33<br>cat_mjlab/pfv2/motion.py:82<br>scripts/pfv2_build.py:66 | selfcheck:A.bank_v2_qc_all_pass; audit (step 0) (A.bank_v2_qc_all_pass PASS) | done |
| A3 | D at 4 phases {0, .25, .5, .75} | cat_mjlab/pfv2/motion.py:35<br>cat_mjlab/pfv2/motion.py:282 | unit (a)-(d) records (k_star) | done |
| A4 | cycle by path speed v_path = (1/(T dt)) sum |dp| | cat_mjlab/pfv2/motion.py:75<br>cat_mjlab/pfv2/motion.py:173 | code reading; bank stores speed_path | done |
| A5 | vertical alignment by median stance-foot sole height | cat_mjlab/pfv2/motion.py:267 | unit renders (D* feet on the floor) | done |
| A6 | elastic default path p* (fixed endpoints, end tangents); D_geo follows p* | cat_mjlab/pfv2/motion.py:192<br>cat_mjlab/pfv2/motion.py:245 | selfcheck:A.elastic_path; unit (b) (A.elastic_path PASS) | done |
| B1 | Q(M): 4-phase D and blends alpha in {0.6, 0.8} | cat_mjlab/pfv2/cf.py:204<br>cat_mjlab/pfv2/cf.py:57 | unit records (Q names) | done |
| B2 | relax head/trunk + knee (upright) | cat_mjlab/pfv2/cf.py:79 | unit (a) | done |
| B3 | relax left / right arm to the multi-subject neutral arm | cat_mjlab/pfv2/cf.py:89<br>cat_mjlab/pfv2/run.py:35 | unit (d) | done |
| B4 | relax swing foot | cat_mjlab/pfv2/cf.py:133 | code reading | done |
| B5 | crab-angle yaw: tau in [-0.2, 0.6] s, interior [0.6 s, T-0.6 s], speed > 0.25, trunk+head+shoulders, alpha_crab in [35, 110] deg, no self-median, theta_path SG, theta_torso from torso_link xmat | cat_mjlab/pfv2/cf.py:94<br>cat_mjlab/pfv2/cf.py:115 | code reading | done |
| B6 | relax pelvis lateral -> p* | cat_mjlab/pfv2/cf.py:128 | unit (b) | done |
| C1 | null from >= 200 straight TRAIN walks (name filter + geometric check) | scripts/pfv2_build.py:100<br>cat_mjlab/pfv2/motion.py:34 | null.json meta (n, windows); unit (c) held-out real walks | done |
| C2 | S_q = mean of top 0.3 s of max_{v in inside_t} d_M(v) | cat_mjlab/pfv2/sig.py:39<br>cat_mjlab/pfv2/sig.py:33 | code reading | done |
| C3 | empirical / GPD p-values; Holm-Bonferroni alpha = 0.05 | cat_mjlab/pfv2/sig.py:85<br>cat_mjlab/pfv2/sig.py:137 | selfcheck:C.holm_and_null (C.holm_and_null PASS) | done |
| C4 | arm null: Mahalanobis of (z_hand - z_pelvis, y_hand torso) + core occupancy (>= 50 % of cycles) | cat_mjlab/pfv2/sig.py:64<br>cat_mjlab/pfv2/sig.py:149 | unit (d) | done |
| D1 | exact box SDF; s = d_k(p_s) - r_s over the 35 primitives; TorchFK Jacobians | cat_mjlab/pfv2/geom.py:33<br>cat_mjlab/pfv2/geom.py:74<br>cat_mjlab/pfv2/geom.py:89<br>cat_mjlab/pfv2/kkt.py:84 | selfcheck:D.box_sdf_formula, D.capsule_vs_bruteforce, D.box_box_sat_equals_collision, E.jacobian_vs_fd (D.box_sdf_formula PASS, D.capsule_vs_bruteforce PASS, D.box_box_sat_equals_collision PASS, E.jacobian_vs_fd PASS) | done |
| D2 | Phi = sum_k w_k sum_s alpha_s phi(s), phi = 1/3 max(0, rho - u)^3; binarize / sharpen w | cat_mjlab/pfv2/geom.py:44<br>cat_mjlab/pfv2/stage2.py:224<br>cat_mjlab/pfv2/stage2.py:369 | selfcheck:D.phi_cubic (D.phi_cubic PASS) | done |
| E1 | J0 with tau_a = sqrt(R/Q) ~ 0.3-0.5 s (body space, allowed by the idea doc) | cat_mjlab/pfv2/kkt.py:108 | unit (e) uses J0 deltas | done |
| E2 | stance contacts J_c with closed-form lambda projection | cat_mjlab/pfv2/kkt.py:140<br>cat_mjlab/pfv2/kkt.py:154<br>cat_mjlab/pfv2/kktterm.py:22 | unit (e) KKT residual true vs perturbed | done (wired last) |
| E3 | KKT residual with SG-smoothed qdd | cat_mjlab/pfv2/kkt.py:96<br>cat_mjlab/pfv2/kktterm.py:66 | unit (e) | done (wired last) |
| F1 | F3: log(1 + sum exp(beta [J(M) - J(q')])) | cat_mjlab/pfv2/objective.py:21 | unit (e) reports it | done (reported) |
| F2 | Fix-4: sum_q w_q log(1 + exp(beta [Phi(M) - Phi(q) + Delta_q])) | cat_mjlab/pfv2/objective.py:16 | unit (e) | done |
| G1 | 10 cm grid; V_Delta = Swept(Q0) minus (Swept(M) dilated by m) | cat_mjlab/pfv2/stage1.py:56 | unit (a)-(d) stage1 records | done |
| G2 | convex problem in w: NLL + KKT LS + lambda1 |w|_1 | cat_mjlab/pfv2/stage1.py:191<br>cat_mjlab/pfv2/kktterm.py:89 | projected-gradient norm and KKT residual of w in each record | done |
| G3 | active voxels (w > 0.05 max w) -> <= 3 boxes; grounded and overhead topologies | cat_mjlab/pfv2/stage1.py:216<br>cat_mjlab/pfv2/run.py:72 | unit (a), (b) | done |
| H1 | Adam ~200 steps x 8 restarts | cat_mjlab/pfv2/stage2.py:48<br>cat_mjlab/pfv2/stage2.py:342 | unit records (hist) | done |
| H2 | 4 primitives: grounded; 2-post bridge (z0 lift <= 15 cm, slim depth); 4-leg table (outward); cantilever (wall >= 1 m, aspect <= 0.8) | cat_mjlab/pfv2/stage2.py:63<br>cat_mjlab/pfv2/stage2.py:165 | unit (a) | done |
| H3 | objective: NLL + small KKT + gamma_D [delta - pen_D]_+ + lambda0 K + lambda_phys R_phys + lambda_sup C_sup + barrier gamma sum max(0, m_target + eps - s)^2, eps = 5 mm | cat_mjlab/pfv2/stage2.py:232<br>cat_mjlab/pfv2/stage2.py:46<br>cat_mjlab/pfv2/stage2.py:280 | unit (a)-(e) | done |
| H4 | rho homotopy 0.60 -> 0.25; transverse (v) before along-path (u) | cat_mjlab/pfv2/stage2.py:351<br>cat_mjlab/pfv2/stage2.py:49 | code reading | done |
| H5 | corridor sealing; symmetric two-wall gap for yaw | cat_mjlab/pfv2/stage2.py:399<br>cat_mjlab/pfv2/run.py:104 | unit renders | done |
| H6 | 100 Hz verify; face-normal shrink for < 1 cm; reject thickness < 4 cm | cat_mjlab/pfv2/stage2.py:485<br>cat_mjlab/pfv2/stage2.py:530 | selfcheck:H.shrink_verify (H.shrink_verify PASS) | done |
| I1 | SVGD P = 6 (3 grounded + 3 overhead/hybrid), target exp(-gamma L), RBF kernel | cat_mjlab/pfv2/svgd.py:42<br>cat_mjlab/pfv2/svgd.py:28<br>cat_mjlab/pfv2/run.py:196 | unit --mode svgd | done (last) |
| I2 | 3-6 distinct verified scenes per window; m_target ~ U(0.055, 0.14) | cat_mjlab/pfv2/run.py:200<br>cat_mjlab/pfv2/svgd.py:87 | unit --mode svgd (distinct count) | done |
| I3 | PF-SVGD = all particles; PF-MAP = best particle | cat_mjlab/pfv2/run.py:249<br>cat_mjlab/pfv2/run.py:256 | unit --mode svgd | done |
| J1 | masked checks (relaxed part / frame mask +-2 frames) vs MAIN boxes; pen_q = max [-d]_+ | cat_mjlab/pfv2/explain.py:40<br>cat_mjlab/pfv2/cf.py:185 | unit (a)-(d) explain records | done |
| J2 | REJECT distinct from FAIL: coverage c_q (tau_a 0.4), R2_KKT (optimal alpha >= 0), alignment | cat_mjlab/pfv2/explain.py:104<br>cat_mjlab/pfv2/explain.py:59<br>cat_mjlab/pfv2/explain.py:71 | unit (d) | done |
| J2b | spec reading: theta* = empty (every structure switched off) is in the MAP domain; c_bar(empty) = 0 -> REJECT, not FAIL; FAIL = no verified non-empty scene and no empty optimum | cat_mjlab/pfv2/run.py:236 | unit (d) --mode svgd (was FAIL before this fix) | done (fix at checkpoint A) |
| J3 | thresholds (c 0.65, R2 0.25, align 0.20) calibrated on TRAIN COS vs TRAIN gestures | cat_mjlab/pfv2/explain.py:24 | after checkpoint A (tuning step) | defaults only |
| J4 | clip-name filter only as a separately reported complement | - | not used anywhere in pfv2 | done |
| K1 | no premature break (all restarts / seeds evaluated) | cat_mjlab/pfv2/run.py:212 | code reading | done |
| K2 | overlap checks include supports | cat_mjlab/pfv2/stage2.py:187<br>cat_mjlab/pfv2/stage2.py:473 | code reading | done |
| K3 | 100 Hz everywhere (verify, masked pen) | cat_mjlab/pfv2/explain.py:46<br>cat_mjlab/pfv2/stage2.py:497 | selfcheck:K.100Hz_sizes (K.100Hz_sizes PASS) | done |
| K4 | same thickness rule for old and new | cat_mjlab/pfv2/stage2.py:540 | applies in the eval step | done |
| Q1 | interpretation, approved by parent 2026-12-03: barrier / Phi sums on 25 Hz optimisation frames inside Adam; exact 100 Hz verify + face-normal shrink after (idea doc §1.3 wording; Fix-4's 100 Hz constraint holds for every emitted scene because the post-check is hard). Conditions: explanation re-checked after a shrink, per-window shrink log, re-optimise with a 100 Hz barrier if > 5 % shrink / > 2 % verify rejects on tuning | cat_mjlab/pfv2/run.py:19<br>cat_mjlab/pfv2/run.py:220<br>cat_mjlab/pfv2/run.py:259 | rec['shrink'], rec['map']['nll_gain']; (c) at tuning | approved |
| Q2 | interpretation, approved by parent 2026-12-03: the 11 body boxes use the separating-axis value (= collision.box_box_separation, the verifier's geometry) in barrier and Phi; idea doc §1.1 allows the 35 proxy primitives | cat_mjlab/pfv2/geom.py:89<br>scripts/pfv2_sat_audit.py:50 | selfcheck:D.sat_exact_face_separated; sat_audit.json (edge-edge share, gap to exact on 5 real windows) (D.sat_exact_face_separated PASS) | approved |
| Q3 | interpretation, approved by parent 2026-12-03: C_sup = summed support-box volume / 2.5e-3 m^3 (5 x 5 x 100 cm post), unitless; the docs name C_sup without a definition and a box count would double-count lambda0 K; lambda_sup tuned on TRAIN | cat_mjlab/pfv2/stage2.py:47 | code reading | approved |
| Q4 | interpretation (docs allow it): body-space J0 over 57 body points | cat_mjlab/pfv2/kkt.py:108 | - | allowed |
| Q5 | interpretation, accepted by parent: gait_bank_v2 = v1 selection rule + Fix-1 QC as pass condition, TRAIN takes only | scripts/pfv2_build.py:66 | selfcheck:A.bank_v2_qc_all_pass (A.bank_v2_qc_all_pass PASS) | accepted |

## Q2(b): separating-axis audit on 5 real windows (`scripts/pfv2_sat_audit.py`)

**Setup.**
- 5 verified TRAIN scenes_v2 windows, one per family: duck, detour, sideways, arms_raised, high_step.
- M at 100 Hz; the 11 body boxes against the main boxes of the PF v2 MAP scene and of the old COS scene.
- Active pair: SAT value u < ρ = 0.25 m.
- Reference distance: the minimum of the exact box SDF over a 40 × 40-per-face sampling of the other box, in both
  directions. Its sampling error is second order, about 1 mm.
- Output: `~/nat_data/pfgen/v2/sat_audit.json`.
- Shares are weighted by active pairs, as the parent's criterion is worded. The first summary weighted by sampled
  pairs (9.85 %); it is kept in the JSON.

| scenes | active pairs | edge–edge axis share | gap > 2 cm | max gap |
|---|---|---|---|---|
| all (PF + COS) | 5,620 | 36 % | **11.2 %** | 8.3 cm |
| PF v2 MAP only (2 windows with boxes) | 1,225 | 30 % | 3.9 % | 5.5 cm |
| old COS only (4 windows) | 4,395 | 37 % | 13.2 % | 8.3 cm |

**Reading.**
- Over all scenes, the parent's flag is met: a gap > 2 cm on more than 10 % of active pairs.
- Most large gaps come from the yawed corridor walls of the sideways window (15.9 %, max 8.3 cm) and from
  arms_raised (10.6 %).
- The PF scenes alone are at 3.9 %. But 3 of the 5 PF runs ended with θ* = ∅ under the untuned thresholds, so the PF
  sample is small.
- SAT is a lower bound on the distance when the boxes are apart. So the barrier is conservative: real clearance is
  up to 8 cm larger than targeted. Φ over-penalises those pairs.
- An alternative, not implemented, because Q2 was approved as SAT: represent each body box by surface points (e.g.
  the 26 points of a 3 × 3 face grid) with the exact point-to-box SDF. This is differentiable, the error is second
  order, and the verifier stays exact.

## Checkpoint A

**Done.**
- Step 0, Fix 1 (gait_bank_v2 and the walking null), and A–K implemented per the conformance table.
- Self-check: 11/11 PASS.
- Unit checks:
  - (c) passes (synthetic walk, and 10/10 real held-out walks EMPTY);
  - (d) passes (REJECT in all three configurations);
  - (b) passes geometrically;
  - (a) passes geometrically only without F2;
  - (e) fails in both cases. NLL and KKT each pick the truth in one case and not in the other.
- No tuning, no held-out evaluation, no cluster.

**Spec-gap fix made here, flagged for review (conformance J2b).**
- θ* = ∅ is now a valid MAP and gives REJECT with c̄ = 0. It was reported as FAIL before.
- This reads spec J literally ("REJECT … distinct from geometric FAIL" when c̄(θ*) < c_min) and changes no
  threshold or term.

**Decisions needed before tuning.** Each is a change to the spec, so nothing has been implemented.

1. **R²_KKT scope.**
   - On the whole window it is about 0 even for the true scenes.
   - Alternative: compute it on the significant counterfactuals' frame/part masks.
   - Or keep the whole window and let TRAIN calibration set R²_min, which would then be near 0 and the leg would
     do nothing.
2. **c̄ aggregation.**
   - Now: over all significant q, weighted.
   - Alternatives: over blocked q only, or the best q per type.
   - The true pillar gets 0.18 / 0.54; both are below 0.65.
3. **Degenerate nulls** (blend80, feet, yaw; blend60 nearly).
   - Alternative: a minimum-effect floor per type, e.g. S must exceed the D-type null's p95, or a pooled null over
     the blend / D types.
4. **Unit pass rule.**
   - Score (a) and (b) geometrically until spec J's thresholds are calibrated on TRAIN.
   - The outcome-level pass cannot hold while the truth is REJECTed.
5. **SAT for the body boxes (Q2 flag met).**
   - The gap is > 2 cm on 11.2 % of active pairs, mostly on old COS walls.
   - Options: keep SAT, or switch the body boxes to surface points with the exact SDF.

**Next after approval** (spec order; TRAIN only):
- tune η1, λ1, λ_bend, η_kkt, γ_post, λ_sup and the J thresholds on TRAIN, plus the Q1(c) shrink / verify-reject
  measurement;
- freeze;
- held-out evaluation (checkpoint B).

## Diagnostic D-q0 (after checkpoint A; `scripts/pfv2_diag_q0.py`)

**Question** (parent, while Neon reviews). Unit (a)'s M is the forward optimum around D0 = `straight_walk(kin, cyc)`,
but check_e evaluates KKT around Dst, a cycle from another take. Is R²_KKT ≈ 0 on the true beam a property of F2 or of
the test construction?

**Method.**
- Same Q, τ_a, contact projection and 25 Hz frames as check_e.
- Beam frames: |x_M − 2.5| < 0.6 m (the unit sanity rule).
- The method code under `cat_mjlab/pfv2` is unchanged.
- JSON: `~/nat_data/pfgen/v2/diag_q0/diag_q0.json`.

**1. KKT residual (α = 1) and R²_KKT (α* ≥ 0), q0 = Dst vs q0 = D0.**

| box set | m_clear 100 Hz (cm) | Dst: resid | Dst: R² (α*) | D0: resid | D0: R² (α*) |
|---|---|---|---|---|---|
| none | — | 1 | 0 | 1 | 0 |
| **true** | 5.5 | **0.979** | **0.023** (1.38) | **0.966** | **0.038** (1.48) |
| z − 0.10 | −4.5 | 1.033 | 0.006 | 1.037 | 0.012 |
| z − 0.05 | 0.5 | 0.993 | 0.012 | 0.983 | 0.022 |
| z + 0.05 | 5.6 | 0.986 | 0.017 | 0.979 | 0.027 |
| z + 0.10 | 7.0 | 0.995 | 0.005 | 0.992 | 0.008 |
| z + 0.20 | 8.0 | 1.001 | 0.000 | 1.001 | 0.000 |
| x − 0.30 | −14.9 | 1.148 | 0 | 1.221 | 0 |
| x − 0.15 | −4.6 | 1.074 | 0.001 | 1.119 | 0.000 |
| x + 0.15 | −7.8 | 1.029 | 0.003 | 1.032 | 0.007 |
| x + 0.30 | −17.1 | 1.086 | 0 | 1.126 | 0 |
| depth × 0.5 | 5.5 | 0.985 | 0.021 | 0.975 | 0.037 |
| depth × 2.0 | −7.8 | 1.103 | 0.002 | 1.151 | 0.003 |

- On beam frames only: Dst gives 0.971 / R² 0.031; D0 is unchanged, because all of D0's r0 lies on the beam frames.
- The truth beats every feasible perturbation (m_clear ≥ 0) on both the residual and R², with either q0 and over the
  window or the beam frames.
- Swapping Dst for D0 raises R² only from 0.023 to 0.038.

**2. Magnitudes.** Euclidean / A-norm.

| | window | beam frames |
|---|---|---|
| ‖r0‖, q0 = Dst | 4.32 / 1.02 | 3.86 / 0.87 (73 % of A² on beam frames) |
| ‖r0‖, q0 = D0 | 3.82 / 0.85 | 3.82 / 0.85 (100 %) |
| ‖Jᵀ∇Φ_true‖ | 0.42 / 0.11 | 0.42 / 0.11 |

- The truth's force is about 7.6× smaller than r0 in A-norm, even with the oracle q0.
- Split of r0 (q0 = D0, A-norm relative to ‖r0‖):
  - Q part Jᵀ Q(p − p0): 0.08;
  - acceleration part Jᵀ R(a − a0): 0.94.
- So r0 is almost entirely the acceleration term.

**3. Forward vs inverse functional.**

| | `synth_cases.forward_solve` | inverse (`kkt.py`) |
|---|---|---|
| body points, Q, R | 57 points, Q = 0.01, R = τ_a²Q = 0.0016 | same |
| kinetic term | ½dt Σ R‖v − v0‖², v = central difference. Its Euler–Lagrange term is a 2-step second difference of the raw M. | R(a − a0), a = 15-point cubic Savitzky–Golay |
| Φ | dt Σ φ(s; ρ = 0.25) at the 250 frames | Σ φ at 25 Hz frames, ρ = 0.25 |
| barrier | γ = 1e4 Σ[0.055 − s]₊² at frames + 3 sub-frames | **not modelled** |
| contacts | κ = 1e3 Σ‖c − c0‖² on the 4 sole corners, stance from D0 | λ projection, stance from M (differs on 2 of 250 frame-foot flags) |
| joint limits / floor | 1e3 Σ hinge excess² / κ Σ[floor − c_z]₊² | not modelled |

**Gradient norms at M** (Euclidean, in the solver's coordinates, all frames):

| term | j0 | pot | bar | con | jl | fl | total |
|---|---|---|---|---|---|---|---|
| norm | 0.312 | 0.011 | 0 | **2.251** | 0 | 0.044 | 2.266 |

- Rebuilding the terms reproduces the solver's cached values exactly.
- Φ's gradient / dt equals KKTTerm's force for the true beam to a relative error of 1e-7. **The F2 force code is
  correct.**

**Split of the inverse residual (q0 = D0), A-norm relative to ‖r0‖:**
- r0(Savitzky–Golay) − r0(forward discretisation): 2.37. The forward's own r0 is 2.82, i.e. 2.8× larger.
- Forward total gradient after the contact projection: 2.80. M is not stationary in the non-contact directions.
- With the forward stance flags, the contact force is annihilated (0). Changing the stance flags leaves the truth's
  residual at 0.9659.
- Inverse residual with the forward discretisation and stance: truth 0.991, R² 0.015; the truth still beats every
  perturbation.

**4. Convergence.**
- Cold start (D0 under the final beam): total gradient 176,442 (barrier 60,546, s_min −9.2 cm).
- At M: total gradient 2.27, 99 % of it from the contact penalty.
- Re-solving from M for 360 more L-BFGS iterations:
  - objective 0.1657 → 0.1340 (−19 %);
  - total gradient 2.27 → 1.03;
  - M moves up to 4.6 cm (root) and 0.12 rad (hinges);
  - s_min 5.501 → 5.497 cm, so the barrier becomes active (6.8e-6).
- The truth on the re-solved M with D0: residual 0.954, R² 0.056.

**Answer.**
- The expected result with D0 (residual ≪ 1, R² ≈ 1) does not appear. The q0 swap is not the cause; it moves R²
  from 0.023 to 0.038.
- The gap comes from the test construction. In order:
  1. **The forward solve is not converged.** The stiff contact penalty (κ = 1e3 vs Q = 0.01) dominates its gradient,
     and its stationarity residual in the non-contact directions is about as large as r0 itself.
  2. **The two J0 discretisations differ by 2.4× r0.** r0 is almost all acceleration, and the forward's 2-step
     difference of the raw L-BFGS motion is much rougher than the Savitzky–Golay acceleration.
  3. **At convergence, the barrier carries the clearance.** The Φ force is 25× smaller than the J0 gradient in
     Euclidean norm, and the inverse models neither the barrier nor the joint limits.
- F2's force code is exact, and the truth wins every comparison.
- A unit (a) that can test R² needs M to be a converged stationary point of the inverse's own functional: the same
  Savitzky–Golay acceleration form, contacts as constraints, and no barrier (or a barrier included in the inverse).
- That changes the test construction, so it is held with the other decisions.
