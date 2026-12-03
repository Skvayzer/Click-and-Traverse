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
  - γ_D [δ − pen_D]₊ phase-averaged, over valid non-support boxes; an off structure cannot block D (review fix 2);
  - λ0·K, K = number of structures (review fix 5);
  - λ_phys·R_phys (sin²2ψ, height / aspect bounds); the 4 cm minimum thickness is hard in the parametrisation
    (review fix 6);
  - overlap barrier γ Σ [ε_o − sep]₊², ε_o = 5 mm, over boxes of distinct structures, support–support pairs inside one
    structure (legs, posts) and structure / room-wall pairs, never a slab and its own supports (parent decisions after
    the review fixes; the window's room walls are drawn once before Stage 2);
  - λ_sup·C_sup;
  - barrier γ Σ [m_target + ε − s]₊², ε = 5 mm; one m_target per window, shared by every restart (review fix 4).
- Schedule: ρ 0.60 → 0.25; along-path parameters frozen for the first 30 % of steps; weights sharpened (τ 1 → 0.05),
  then binarised.
- Finalisation:
  - COS room walls;
  - corridor sealing (limit from the outermost box, no overlap with structures or room walls, cantilever aspect kept;
    review fix 8);
  - COS distractors;
  - exact 100 Hz synth.verify, with a face-normal shrink for violations < 1 cm (face from the closest point, supports
    follow; review fix 7), a reject below 4 cm thickness and a reject on a box overlap deeper than 1 cm (review
    fix 8, tolerance revised by the parent; the scene's max overlap is logged);
  - candidates ranked by L of the kept (binarised) boxes (review fix 5);
  - the explanation re-checked on the final boxes (parent condition Q1a).

**J. Explanation and REJECT** (`explain.py`)
- Per significant q: pen_q at 100 Hz on its mask against the MAIN boxes (supports have role "support" and are not
  counted; review fix 1). A q is blocked if pen_q > 3 cm.
- REJECT (distinct from FAIL = no verified restart) when θ* = ∅ (all structures off, or an empty Stage 1: review
  fix 3) or when any of these holds:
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
`~/nat_data/pfgen/v2/selfcheck.json`: 18/18 PASS after the review fixes, the overlap barrier and the 1 cm overlap
tolerance (11/11 at checkpoint A). Rows R1–R9 are the bug fixes after the Neon code review; R10 is the overlap barrier
(support–support pairs added in the revision); R11 is the 1 cm overlap tolerance of `finalize`.

| id | spec item | code | check | status |
|---|---|---|---|---|
| A1 | C0-levelled windows; solver gets no family / events labels | cat_mjlab/pfv2/run.py:137<br>scripts/pfv2_build.py:131 | run_window(ctx, M, wid, take) has no label argument; unit (a)-(d) windows carry none | done |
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
| D2 | Phi = sum_k w_k sum_s alpha_s phi(s), phi = 1/3 max(0, rho - u)^3; binarize / sharpen w | cat_mjlab/pfv2/geom.py:44<br>cat_mjlab/pfv2/stage2.py:269<br>cat_mjlab/pfv2/stage2.py:434 | selfcheck:D.phi_cubic (D.phi_cubic PASS) | done |
| E1 | J0 with tau_a = sqrt(R/Q) ~ 0.3-0.5 s (body space, allowed by the idea doc) | cat_mjlab/pfv2/kkt.py:108 | unit (e) uses J0 deltas | done |
| E2 | stance contacts J_c with closed-form lambda projection | cat_mjlab/pfv2/kkt.py:140<br>cat_mjlab/pfv2/kkt.py:154<br>cat_mjlab/pfv2/kktterm.py:22 | unit (e) KKT residual true vs perturbed | done (wired last) |
| E3 | KKT residual with SG-smoothed qdd | cat_mjlab/pfv2/kkt.py:96<br>cat_mjlab/pfv2/kktterm.py:66 | unit (e) | done (wired last) |
| F1 | F3: log(1 + sum exp(beta [J(M) - J(q')])) | cat_mjlab/pfv2/objective.py:21 | unit (e) reports it | done (reported) |
| F2 | Fix-4: sum_q w_q log(1 + exp(beta [Phi(M) - Phi(q) + Delta_q])) | cat_mjlab/pfv2/objective.py:16 | unit (e) | done |
| G1 | 10 cm grid; V_Delta = Swept(Q0) minus (Swept(M) dilated by m) | cat_mjlab/pfv2/stage1.py:56 | unit (a)-(d) stage1 records | done |
| G2 | convex problem in w: NLL + KKT LS + lambda1 |w|_1 | cat_mjlab/pfv2/stage1.py:191<br>cat_mjlab/pfv2/kktterm.py:89 | projected-gradient norm and KKT residual of w in each record | done |
| G3 | active voxels (w > 0.05 max w) -> <= 3 boxes; grounded and overhead topologies | cat_mjlab/pfv2/stage1.py:216<br>cat_mjlab/pfv2/run.py:72 | unit (a), (b) | done |
| H1 | Adam ~200 steps x 8 restarts | cat_mjlab/pfv2/stage2.py:66<br>cat_mjlab/pfv2/stage2.py:396 | unit records (hist) | done |
| H2 | 4 primitives: grounded; 2-post bridge (z0 lift <= 15 cm, slim depth); 4-leg table (outward); cantilever (wall >= 1 m, aspect <= 0.8) | cat_mjlab/pfv2/stage2.py:86<br>cat_mjlab/pfv2/stage2.py:195 | unit (a) | done |
| H3 | objective: NLL + small KKT + gamma_D [delta - pen_D]_+ + lambda0 K (K = number of structures) + lambda_phys R_phys + lambda_sup C_sup + barrier gamma sum max(0, m_target + eps - s)^2, eps = 5 mm | cat_mjlab/pfv2/stage2.py:277<br>cat_mjlab/pfv2/stage2.py:61<br>cat_mjlab/pfv2/stage2.py:334 | unit (a)-(e); selfcheck:REV.dmargin_positive_when_D_unblocked (REV.dmargin_positive_when_D_unblocked PASS) | done |
| H4 | rho homotopy 0.60 -> 0.25; transverse (v) before along-path (u) | cat_mjlab/pfv2/stage2.py:405<br>cat_mjlab/pfv2/stage2.py:67 | code reading | done |
| H5 | corridor sealing (limit from the outermost box incl. supports; no overlap with other structures or room walls; cantilever reach / wall length kept <= 0.8); symmetric two-wall gap for yaw | cat_mjlab/pfv2/stage2.py:465<br>cat_mjlab/pfv2/stage2.py:523<br>cat_mjlab/pfv2/run.py:104 | selfcheck:REV.seal_aspect_and_walls; unit renders (REV.seal_aspect_and_walls PASS) | done |
| H6 | 100 Hz verify; face-normal shrink for < 1 cm (face from the closest point, supports follow); reject thickness < 4 cm or a box overlap deeper than 1 cm (R11) | cat_mjlab/pfv2/stage2.py:650<br>cat_mjlab/pfv2/stage2.py:587<br>cat_mjlab/pfv2/stage2.py:697 | selfcheck:H.shrink_verify, REV.shrink_one_step_bottom_face (H.shrink_verify PASS, REV.shrink_one_step_bottom_face PASS) | done |
| I1 | SVGD P = 6 (3 grounded + 3 overhead/hybrid), target exp(-gamma L), RBF kernel | cat_mjlab/pfv2/svgd.py:42<br>cat_mjlab/pfv2/svgd.py:28<br>cat_mjlab/pfv2/run.py:206 | unit --mode svgd | done (last) |
| I2 | 3-6 distinct verified scenes per window; m_target ~ U(0.055, 0.14), one draw per window shared by all restarts / particles | cat_mjlab/pfv2/run.py:212<br>cat_mjlab/pfv2/svgd.py:87 | unit --mode svgd (distinct count) | done |
| I3 | PF-SVGD = all particles; PF-MAP = best particle | cat_mjlab/pfv2/run.py:274<br>cat_mjlab/pfv2/run.py:281 | unit --mode svgd | done |
| J1 | masked checks (relaxed part / frame mask +-2 frames) vs MAIN boxes; pen_q = max [-d]_+ | cat_mjlab/pfv2/explain.py:40<br>cat_mjlab/pfv2/cf.py:185 | selfcheck:REV.masked_check_ignores_supports; unit (a)-(d) explain records (REV.masked_check_ignores_supports PASS) | done |
| J2 | REJECT distinct from FAIL: coverage c_q (tau_a 0.4), R2_KKT (optimal alpha >= 0), alignment | cat_mjlab/pfv2/explain.py:104<br>cat_mjlab/pfv2/explain.py:59<br>cat_mjlab/pfv2/explain.py:71 | unit (d) | done |
| J2b | spec reading: theta* = empty (every structure switched off) is in the MAP domain; c_bar(empty) = 0 -> REJECT, not FAIL (also for an empty Stage 1); FAIL = no verified non-empty scene and no empty optimum | cat_mjlab/pfv2/run.py:263<br>cat_mjlab/pfv2/run.py:130 | unit (d) --mode svgd (was FAIL before this fix) | done (fix at checkpoint A) |
| J3 | thresholds (c 0.65, R2 0.25, align 0.20) calibrated on TRAIN COS vs TRAIN gestures | cat_mjlab/pfv2/explain.py:24 | after checkpoint A (tuning step) | defaults only |
| J4 | clip-name filter only as a separately reported complement | - | not used anywhere in pfv2 | done |
| K1 | no premature break (all restarts / seeds evaluated) | cat_mjlab/pfv2/run.py:232 | code reading | done |
| K2 | overlap checks include supports; overlap barrier in the optimiser (R10, support-support pairs included); the final scene is rejected for an overlap deeper than 1 cm (R11) | cat_mjlab/pfv2/stage2.py:216<br>cat_mjlab/pfv2/stage2.py:557<br>cat_mjlab/pfv2/stage2.py:563 | selfcheck:REV.seal_aspect_and_walls, REV.overlap_tolerance_1cm; unit records (finalize.overlap_ok, overlap_max) (REV.seal_aspect_and_walls PASS, REV.overlap_tolerance_1cm PASS) | done |
| K3 | 100 Hz everywhere (verify, masked pen) | cat_mjlab/pfv2/explain.py:46<br>cat_mjlab/pfv2/stage2.py:664 | selfcheck:K.100Hz_sizes (K.100Hz_sizes PASS) | done |
| K4 | same thickness rule for old and new (hard in the parametrisation: every half extent >= 2.05 cm) | cat_mjlab/pfv2/stage2.py:708<br>cat_mjlab/pfv2/stage2.py:62 | applies in the eval step | done |
| R1 | review fix 1: supports emitted with role 'support'; masked check / alignment see main elements only; thickness, R2_KKT, final NLL, unit checks and the SAT audit see main + support | cat_mjlab/pfv2/stage2.py:448<br>cat_mjlab/pfv2/run.py:243<br>scripts/pfv2_unit.py:62 | selfcheck:REV.masked_check_ignores_supports (REV.masked_check_ignores_supports PASS) | fixed |
| R2 | review fix 2: D margin on valid non-support rows only; an off structure cannot block D (s_eff = s + (1 - w) 2 m); pen floored at -1 m | cat_mjlab/pfv2/stage2.py:310<br>cat_mjlab/pfv2/stage2.py:63 | selfcheck:REV.dmargin_positive_when_D_unblocked (REV.dmargin_positive_when_D_unblocked PASS) | fixed |
| R3 | review fix 3: empty Stage 1 -> REJECT (empty_theta), not FAIL | cat_mjlab/pfv2/run.py:197 | code reading (no unit case has an empty Stage 1) | fixed |
| R4 | review fix 4: one m_target per window, shared by restarts / particles | cat_mjlab/pfv2/run.py:212 | unit records (rec['m_target']) | fixed |
| R5 | review fix 5: MDL counts structures; candidates ranked by L of the kept (binarised) boxes | cat_mjlab/pfv2/stage2.py:325<br>cat_mjlab/pfv2/stage2.py:422<br>cat_mjlab/pfv2/run.py:227 | unit records (L = kept, L_soft = tau1) | fixed |
| R6 | review fix 6: 4 cm thickness hard in the parametrisation (half extent >= 2.05 cm for slabs, posts, legs, walls) | cat_mjlab/pfv2/stage2.py:62<br>cat_mjlab/pfv2/stage2.py:135 | unit records (thick_ok rejects) | fixed |
| R7 | review fix 7: shrink face from the closest point (-ds/dc), supports follow a moved slab face | cat_mjlab/pfv2/stage2.py:587<br>cat_mjlab/pfv2/stage2.py:609 | selfcheck:REV.shrink_one_step_bottom_face (REV.shrink_one_step_bottom_face PASS) | fixed |
| R8 | review fix 8: seal keeps the cantilever aspect, measures the limit from the outermost box, never overlaps a room wall; finalize gets a hard overlap check (tolerance revised to 1 cm in R11) | cat_mjlab/pfv2/stage2.py:523<br>cat_mjlab/pfv2/stage2.py:563 | selfcheck:REV.seal_aspect_and_walls (REV.seal_aspect_and_walls PASS) | fixed |
| R9 | review fix 9: Sweeper index clamped to [0, shape - 1] | cat_mjlab/pfv2/grid.py:114 | selfcheck:REV.frame_max_at_zmax (REV.frame_max_at_zmax PASS) | fixed |
| R10 | parent decisions after the fixes: overlap barrier gamma sum max(0, eps_o - sep)^2, eps_o = 5 mm, gamma = the clearance barrier's (1e4), over boxes of distinct structures, support-support pairs inside one structure (legs, posts; revised) and structure / room-wall pairs, never a slab and its own supports; it replaces the soft overlap penalty in R_phys; the window's room walls drawn once before Stage 2 | cat_mjlab/pfv2/stage2.py:216<br>cat_mjlab/pfv2/stage2.py:227<br>cat_mjlab/pfv2/stage2.py:328<br>cat_mjlab/pfv2/stage2.py:690<br>cat_mjlab/pfv2/run.py:216 | selfcheck:REV.overlap_barrier_margin; unit records (parts.ovl_barrier) (REV.overlap_barrier_margin PASS) | done |
| R11 | parent decision, revised: finalize rejects only an overlap deeper than OVERLAP_TOL = 1 cm (the verify-shrink scale; COS has no overlap check and static MuJoCo boxes do not collide), on every pair overlaps() checks (structure vs other structures, room walls, distractors; supports of one structure vs each other); the scene's max overlap is logged (finalize.overlap_max) | cat_mjlab/pfv2/stage2.py:64<br>cat_mjlab/pfv2/stage2.py:709<br>cat_mjlab/pfv2/stage2.py:712 | selfcheck:REV.overlap_tolerance_1cm; unit records (finalize.overlap_max); overlap histogram (REV.overlap_tolerance_1cm PASS) | done |
| Q1 | interpretation, approved by parent 2026-12-03: barrier / Phi sums on 25 Hz optimisation frames inside Adam; exact 100 Hz verify + face-normal shrink after (idea doc §1.3 wording; Fix-4's 100 Hz constraint holds for every emitted scene because the post-check is hard). Conditions: explanation re-checked after a shrink, per-window shrink log, re-optimise with a 100 Hz barrier if > 5 % shrink / > 2 % verify rejects on tuning | cat_mjlab/pfv2/run.py:19<br>cat_mjlab/pfv2/run.py:246<br>cat_mjlab/pfv2/run.py:284 | rec['shrink'], rec['map']['nll_gain']; (c) at tuning | approved |
| Q2 | interpretation, approved by parent 2026-12-03: the 11 body boxes use the separating-axis value (= collision.box_box_separation, the verifier's geometry) in barrier and Phi; idea doc §1.1 allows the 35 proxy primitives | cat_mjlab/pfv2/geom.py:89<br>scripts/pfv2_sat_audit.py:50 | selfcheck:D.sat_exact_face_separated; sat_audit.json (edge-edge share, gap to exact on 5 real windows) (D.sat_exact_face_separated PASS) | approved |
| Q3 | interpretation, approved by parent 2026-12-03: C_sup = summed support-box volume / 2.5e-3 m^3 (5 x 5 x 100 cm post), unitless; the docs name C_sup without a definition and a box count would double-count lambda0 K; lambda_sup tuned on TRAIN | cat_mjlab/pfv2/stage2.py:65 | code reading | approved |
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

## Bug fixes after the Neon code review (2026-12-03)

**Scope** (parent, after checking the review against the code: `neon_code_review_verification.md` in the checkpoint-A
artifacts).
- Fix only the VERIFIED bugs that matter under every direction (Neon keeps stage2 / geom / pairs / grid for its
  Approach A).
- No spec change: F2, SVGD, c_q, blend, null and λ_bend are untouched.
- No new unit cases, no tuning, no held-out evaluation, no cluster, no R² frames_mask. The 5 decisions stay on hold.
- Conformance rows R1–R9 map each fix to its code and its check.

**The fixes.**

| # | verified bug | fix | check |
|---|---|---|---|
| 1 | Supports (posts, legs, cantilever walls) were emitted with `role="main"`, so the masked check and the alignment counted them as the obstacle | `to_boxes` gives them `role="support"`; `kind` and `support` are kept. The masked check and alignment (`explain.py`) now see main elements only, as Fix 1.2 says. Every other filter that must still see supports now reads main + support: the thickness check in `finalize`, R²_KKT and the final NLL (`run.py`), `structures()` and the renders (`pfv2_unit.py`), `svgd.same_scene`, and `pfv2_sat_audit.pairs_stats`. `synth.verify` (COS code) is unchanged: D must touch the main element, and supports are neither main nor non-main, as in COS. The true beam's posts (`synth_cases.beam`) are also supports now | selfcheck REV.masked_check_ignores_supports |
| 2 | The D margin was dead (49/49 recorded values were 0): unused slots are ghost boxes at x0 = y0 = 0, and invalid rows were not masked | D-margin rows are restricted to valid, non-support boxes. An off structure cannot block D: s_eff = s + (1 − w)·2 m. The soft penetration is floored at −1 m, which is also its value when no row lies within the cut-off, as before. The old log-w weighting is replaced by s_eff | selfcheck REV.dmargin_positive_when_D_unblocked |
| 3 | An empty Stage 1 gave FAIL | REJECT with θ* = ∅ (c̄ = 0, reasons coverage + empty_theta), the same record as J2b (`run._empty_map`) | code reading (no unit case has an empty Stage 1) |
| 4 | m_target was drawn per restart, so the MAP could pick the easiest target | one draw per window, shared by every restart and particle; stored as `rec["m_target"]` | unit records |
| 5 | The MDL counted boxes (NBOX), and a dropped structure still paid barrier and phys cost in the ranking L | MDL = Σ_k w_k (structures; supports are paid through C_sup, as in Q3). Candidates are ranked by L of the kept boxes: the objective on a copy where structures with w < 0.5 at τ = 1e-3 are invalid (`stage2.kept`). The soft L at τ1 is kept as `L_soft` | unit records (`L`, `L_soft`) |
| 6 | Verified scenes were killed by the 4 cm thickness rule (spec (a) candidates 4 and 5) | The rule is hard in the parametrisation: every half extent is ≥ HMIN = 2.05 cm. hu, hv = HMIN + softplus; grounded height ≥ 2·HMIN; slab half-thickness ≥ HMIN; post, leg and wall thickness ≥ HMIN; the slab bottom z0 = 2·HMIN + softplus₁₀₀(p − 2·HMIN), which is the identity to < 1e-10 m above 0.25 m and keeps support heights ≥ 4.1 cm. Initial sizes in metres are unchanged | unit records (thick_ok rejects) |
| 7 | `shrink_verify` chose the face from the primitive centre | The face is the largest box-local component of the outward normal −∂s/∂c at the closest point, from autograd of the exact separation (`_face_toward`). The supports of the structure follow a moved slab face: a raised bottom lifts post and leg tops; posts, legs or a cantilever wall on a moved side shift with it; a centred post is clipped to the face; a lowered top lowers a cantilever wall's top (`_shrink_face`). A shrink that would cut a support's attachment face is rejected. The 100 Hz upsampling is hoisted out of the loop | selfcheck REV.shrink_one_step_bottom_face |
| 8 | `seal()` (Neon's claims, verified here on the saved scenes): the unit_svgd (a) MAP has cantilever aspects 1.206 and 1.026 (> 0.8), and its cantilever wall overlaps the room wall by 5.4 cm. `finalize` had no hard overlap test: the unit_lean (b) MAP has a 4 mm overlap between two structures | The extension limit is measured from the structure's outermost box, supports included. Each extension step is checked against other structures **and the room walls**. A cantilever wall's half length grows to ≥ max(new hv / 0.8, new hu). `finalize` rejects any overlap (`stage2.overlaps`, tolerance 0.1 mm): structure boxes vs other structures, room walls and distractors, and the supports of one structure against each other. A support touching its own slab is the attachment, not an overlap | selfcheck REV.seal_aspect_and_walls |
| 9 | `Sweeper` voxel indices were clamped only from below; `frame_max` reads `fld[flat]` before the mask | clamp to [0, shape − 1] on every axis | selfcheck REV.frame_max_at_zmax |

**Self-check: 16/16 PASS** (`~/nat_data/pfgen/v2/selfcheck.json`). The Neon §5(f) invariants:

| invariant | setup | result |
|---|---|---|
| REV.dmargin_positive_when_D_unblocked | D = a straight walk that starts at the origin, where the unused slots sit | on-path box switched off: **1.03**; box on but 3 m away: **1.03**; slab 0.6 m above D with its posts 12 cm inside D: **0.654**; control, a box D walks through: **0** |
| REV.masked_check_ignores_supports | a 20 × 20 × 150 cm box on the path | pen **0** as a support vs 0.186 m as main; alignment NaN with supports only vs 0.123 as main |
| REV.seal_aspect_and_walls | cantilever slab above the head (reach 0.80 m, wall 1.2 m); room walls at ±1.6 m | extension 0.497 m, stopping 0.5 mm short of the room wall; aspect 0.667 → **0.800** (wall length grows to 1.62 m); no overlap |
| REV.shrink_one_step_bottom_face | 2 m long slab on 2 posts, 5.0 mm too low | **1** shrink: bottom face (normal (0, 0, −1.000)) up by 6.0 mm; top unchanged; post tops follow (gap 0); m_clear 5.1 cm |
| REV.frame_max_at_zmax | walk lifted so primitive centres reach 2.15 m (> ZMAX 2.10) over the grid's last x row | no error; per-frame maxima equal those of an enlarged reference grid (max diff 0) |

Note: the old H.shrink_verify case (a slab 40 cm long) still needs two steps, because two different contacts are
violated: its bottom face first, then its +x side face at another frame (normal (0.993, 0, −0.119)). So it is not
evidence of the wrong-face bug; the old and new face rules agree on it.

**Regression check: unit (a)–(d), spec and lean, before vs after.**
- Before: checkpoint-A runs (`unit_{spec,lean}` for a–c, `unit_{spec,lean}_d` for d).
- After: `~/nat_data/pfgen/v2/unit_{spec,lean}_fix`, run with the same command (cases a–e, 10 real walks for (c)).
- Local CPU, 2 processes × 4 threads, peak RSS 4.2 / 3.2 GB, wall clock 8.4 / 5.8 min (spec / lean).
- Table: `scripts/pfv2_regress_table.py` → `~/nat_data/pfgen/v2/fix_review/regress_table.json`.
- "dmargin (MAP)" is from the soft τ1 evaluation before and the kept-box evaluation after.
- These unit cases are known to be weak (Neon §5), so this is a regression check, not a result.

| config | case | | outcome | geometric | dmargin (MAP) | cands dmargin > 0 | thick_ok rejects | overlap rejects | verified / all-off / restarts | MAP topology | slab bottom (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec | (a) | before | REJECT | False | 0.000 | 0/8 | 3 | 0 | 3 / 1 / 8 | bridge, bridge | 1.146 |
| spec | (a) | after | REJECT | False | 0.000 | 0/8 | 0 | 2 | 1 / 0 / 8 | cantilever, cantilever | 1.087 |
| spec | (b) | before | REJECT | True | 0.000 | 0/8 | 0 | 0 | 2 / 6 / 8 | grounded | — |
| spec | (b) | after | REJECT | True | 0.000 | 6/8 | 0 | 0 | 8 / 0 / 8 | grounded | — |
| spec | (c) | before | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (c) | after | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (d) | before | REJECT | True | — | 0/8 | 0 | 0 | 1 / 7 / 8 | — | — |
| spec | (d) | after | REJECT | True | 0.000 | 1/8 | 0 | 5 | 2 / 0 / 8 | grounded | — |
| lean | (a) | before | REJECT | True | 0.000 | 0/8 | 2 | 0 | 4 / 2 / 8 | bridge | 1.137 |
| lean | (a) | after | REJECT | True | 0.000 | 2/8 | 0 | 1 | 3 / 0 / 8 | bridge | 1.063 |
| lean | (b) | before | REJECT | True | 0.000 | 0/8 | 3 | 0 | 4 / 1 / 8 | grounded, grounded | — |
| lean | (b) | after | FAIL | False | — | 0/8 | 0 | 8 | 0 / 0 / 8 | — | — |
| lean | (c) | before | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (c) | after | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (d) | before | REJECT | True | 0.000 | 0/8 | 6 | 0 | 2 / 0 / 8 | grounded | — |
| lean | (d) | after | REJECT | True | 0.000 | 1/8 | 0 | 5 | 2 / 0 / 8 | grounded | — |

**Changes, case by case.**
- **thick_ok rejects: 14 → 0** over the six (a)/(b)/(d) rows, since the 4 cm rule is now hard in the parametrisation.
- **D margin alive.** Candidates with dmargin > 0 went from 0/48 to 10/48. Every MAP scene still has dmargin 0,
  because each one penetrates D by ≥ δ = 3 cm.
- **Overlap rejects: 0 → 21.** In 15 of the 21, the scene also fails the 100 Hz verify; in 6, the overlap is the only
  reason.
- **lean (b): REJECT → FAIL.** This is the one outcome regression.
  - The two lowest-L restarts (two grounded boxes each, L 8.75 and 10.53) are rejected only by the new overlap test:
    their boxes overlap by 5.1 mm and 8.2 mm.
  - The other six restarts fail verify (17 cm violations).
  - The checkpoint-A MAP was the same kind of grounded pair, with a 4 mm overlap that nothing checked.
  - In the optimiser, overlap is a soft penalty (λ_phys·s² = 0.26 at 5 mm), so millimetre overlaps survive; the
    final check is now hard.
  - Two possible fixes, neither implemented: resolve small overlaps after optimisation, or make non-overlap hard in
    the optimiser, as was done for thickness. This is a decision for the parent.
- **spec (d): θ* = ∅ → a grounded box at the right arm's swing.** Still REJECT: c̄ 0.21, coverage + R²_KKT.
  - Before, 7 of 8 restarts switched everything off; now none do.
  - Inference: with the D margin alive, θ = ∅ pays γ_D·(δ + 1 m) = 10.3, more than the L of a small box that blocks D
    (3.26). This is the spec's term working.
- **spec (a): bridge pair (bottom 1.146 m) → cantilever pair (lowest slab bottom 1.087 m).** Still two overhead
  structures, so the geometric check still fails.
  - The lower-L bridge restarts (L 17.03) are now verify-rejected, with 1.5 and 2.1 cm violations at 100 Hz.
  - Verify rejects in (a): spec 2 → 5, lean 0 → 5.
  - This window's shared m_target is 0.061 m, the first draw. At checkpoint A the restarts had 0.061–0.137 and the
    spec MAP used 0.118.
  - Inference: with a target near the low end, the 25 Hz barrier leaves 1–2 cm violations at 100 Hz on this fast duck
    (x-speed up to 3.1 m/s). This is the verify-reject rate that the Q1 condition measures at tuning.
- **lean (a): bridge bottom 1.137 → 1.063 m** (truth 1.05). The geometric check passes before and after.
- **spec (b):** 2 verified + 6 all-off → 8 verified. The MAP is the same grounded box on the line and passes
  geometrically.
- **(c):** EMPTY, and 10/10 real held-out walks EMPTY, in both configurations; unchanged.
- **Truth explanations:** c̄ unchanged (a 0.80, b 0.18), so the beam's posts, now ignored by the masked check,
  did not contribute to its coverage.
  - The spec (a) truth now lists r2_kkt among its reasons. That is reporting, not a fix: the checkpoint-A JSON predates
    the line that copies (e)'s R² into the truth row, and the checkpoint-A doc table added it by hand.
  - (e) flags unchanged: (a) Fix-4 ✗, F3 ✗, KKT ✓, R² ✓ (best other: z + 0.05); (b) Fix-4 ✓, F3 ✓, KKT ✗, R² ✗.

**Not rerun or not changed.**
- SVGD (not asked).
- The SAT audit: only its filter changed. PF scenes counted supports already; COS scenes now count theirs too, so the
  COS side would change if it were rerun.
- The R² frames_mask, every spec item and threshold, and the 5 held decisions.

### Overlap barrier (parent decision after the fixes, 2026-12-03)

**Decision.**
- The soft λ_phys·[−sep]₊² penalty between structures is replaced by a barrier γ·Σ max(0, ε_o − sep)², the same form
  as the clearance barrier.
  - ε_o = 5 mm, and γ = 1e4, the clearance barrier's γ.
  - sep is the exact separating-axis value (`geom.body_box_signed`).
  - Pairs: boxes of distinct structures, and a structure box with a room wall. Never a slab with its own supports.
- `finalize` keeps its zero-overlap reject as the safety net. No post-hoc resolver. (Revised below: 1 cm tolerance.)

**Implementation** (conformance R10).
- `stage2.overlap_barrier` adds γ·(clearance barrier + overlap barrier) to L and records `parts.ovl_barrier`.
- **Room walls.**
  - Structure / room-wall pairs need the walls during Stage 2. So the window's two room walls are now drawn once,
    before Stage 2, by `stage2.window_walls` with the window seed (the walls restart 0 drew before).
  - The barrier and `finalize` share these walls for every restart.
  - Before, each restart drew its own walls inside `finalize`. Distractors are still drawn per restart.
- **Not covered: support–support pairs of one structure** (table legs, bridge posts; added in the revision below).
  - They stay in the soft R_phys term with margin 0, as before, because the decision names only distinct structures
    and room walls.
  - Flag: all 5 overlap rejects whose overlap barrier is 0 are leg–leg overlaps inside one table (sep −7.7 to
    −16.6 mm). With legs ≥ 2.05 cm, four legs cannot fit under a slab shallower than 8.2 cm along the path.
  - One of these 5 (spec (a), restart 7) is rejected by this overlap alone; the other 4 also fail verify.

**Self-check: 17/17 PASS.** REV.overlap_barrier_margin:
- 3 mm gap between two structures: 4.0e-6 = (5 − 3 mm)²;
- 10 mm gap: 0;
- slab with its own posts: 0;
- 2 mm from a room wall: 9.0e-6;
- all equal to the exact-separation reference;
- the gradient pushes the two boxes apart.

**Regression check** (`~/nat_data/pfgen/v2/unit_{spec,lean}_ob`).
- Same command and limits as above; peak RSS 4.4 / 3.3 GB, wall clock 8.5 / 6.0 min.
- These unit cases are weak (Neon §5), so this is a regression check, not a result.

Compact view, one column per state:

| config | case | before | after fixes | after overlap barrier |
|---|---|---|---|---|
| spec | (a) | REJECT ✗; bridge, bridge, bottom 1.146; thick 3, overlap 0 | REJECT ✗; cantilever, cantilever, bottom 1.087; thick 0, overlap 2 | REJECT ✗; bridge, bridge, bottom 1.063; thick 0, overlap 2 |
| spec | (b) | REJECT ✓; grounded; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 0 |
| spec | (c) | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 |
| spec | (d) | REJECT ✓; θ* = ∅; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 5 | REJECT ✓; grounded; thick 0, overlap 3 |
| lean | (a) | REJECT ✓; bridge, bottom 1.137; thick 2, overlap 0 | REJECT ✓; bridge, bottom 1.063; thick 0, overlap 1 | REJECT ✓; table, bottom 1.062; thick 0, overlap 0 |
| lean | (b) | REJECT ✓; grounded, grounded; thick 3, overlap 0 | FAIL ✗; —; thick 0, overlap 8 | FAIL ✗; —; thick 0, overlap 8 |
| lean | (c) | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 |
| lean | (d) | REJECT ✓; grounded; thick 6, overlap 0 | REJECT ✓; grounded; thick 0, overlap 5 | REJECT ✓; grounded; thick 0, overlap 3 |

Full table:

| config | case | | outcome | geometric | dmargin (MAP) | cands dmargin > 0 | thick_ok rejects | overlap rejects | verified / all-off / restarts | MAP topology | slab bottom (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec | (a) | before | REJECT | False | 0.000 | 0/8 | 3 | 0 | 3 / 1 / 8 | bridge, bridge | 1.146 |
| spec | (a) | after fixes | REJECT | False | 0.000 | 0/8 | 0 | 2 | 1 / 0 / 8 | cantilever, cantilever | 1.087 |
| spec | (a) | after overlap barrier | REJECT | False | 0.000 | 0/8 | 0 | 2 | 3 / 0 / 8 | bridge, bridge | 1.063 |
| spec | (b) | before | REJECT | True | 0.000 | 0/8 | 0 | 0 | 2 / 6 / 8 | grounded | — |
| spec | (b) | after fixes | REJECT | True | 0.000 | 6/8 | 0 | 0 | 8 / 0 / 8 | grounded | — |
| spec | (b) | after overlap barrier | REJECT | True | 0.000 | 6/8 | 0 | 0 | 8 / 0 / 8 | grounded | — |
| spec | (c) | before | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (c) | after fixes | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (c) | after overlap barrier | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (d) | before | REJECT | True | — | 0/8 | 0 | 0 | 1 / 7 / 8 | — | — |
| spec | (d) | after fixes | REJECT | True | 0.000 | 1/8 | 0 | 5 | 2 / 0 / 8 | grounded | — |
| spec | (d) | after overlap barrier | REJECT | True | 0.000 | 1/8 | 0 | 3 | 2 / 0 / 8 | grounded | — |
| lean | (a) | before | REJECT | True | 0.000 | 0/8 | 2 | 0 | 4 / 2 / 8 | bridge | 1.137 |
| lean | (a) | after fixes | REJECT | True | 0.000 | 2/8 | 0 | 1 | 3 / 0 / 8 | bridge | 1.063 |
| lean | (a) | after overlap barrier | REJECT | True | 0.000 | 2/8 | 0 | 0 | 4 / 0 / 8 | table | 1.062 |
| lean | (b) | before | REJECT | True | 0.000 | 0/8 | 3 | 0 | 4 / 1 / 8 | grounded, grounded | — |
| lean | (b) | after fixes | FAIL | False | — | 0/8 | 0 | 8 | 0 / 0 / 8 | — | — |
| lean | (b) | after overlap barrier | FAIL | False | — | 0/8 | 0 | 8 | 0 / 0 / 8 | — | — |
| lean | (c) | before | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (c) | after fixes | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (c) | after overlap barrier | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (d) | before | REJECT | True | 0.000 | 0/8 | 6 | 0 | 2 / 0 / 8 | grounded | — |
| lean | (d) | after fixes | REJECT | True | 0.000 | 1/8 | 0 | 5 | 2 / 0 / 8 | grounded | — |
| lean | (d) | after overlap barrier | REJECT | True | 0.000 | 1/8 | 0 | 3 | 2 / 0 / 8 | grounded | — |

**Notes.**
- **lean (b) is still FAIL.** The two former-best restarts are both pairs of grounded boxes:
  - restart 0: overlap 5.1 → **0.42 mm**, L 8.75 → 8.91;
  - restart 1: overlap 8.2 → **3.5 mm**, L 10.53 → 10.73.
  - Both pass the 100 Hz verify (m_clear 10.8 and 10.4 cm). Only the zero-overlap reject rejects them.
  - Diagnostic rerun of lean (b) with the optimiser history (`fix_review/diag_lean_b_hist.json`; it reproduces these
    numbers exactly): the overlap barrier is still falling at the last step. Restart 0 goes 4.8e-5 → 3.0e-5 over
    steps 180–199, restart 1 goes 1.15e-4 → 7.3e-5, and L goes 9.19 → 8.94.
  - So the remaining overlap comes from the 200-step budget, not from an equilibrium: the optimiser is still separating
    the boxes when it stops. The step count is a tuning item and was not changed.
  - The other six restarts still fail verify (17 cm).
- **Overlap rejects: 21 → 16** over the (a)/(b)/(d) rows.
  - Rejects involving a room wall: 12 → 4.
  - Rejects where the overlap is the only reason: 6 → 5.
    - The two lean (b) restarts above.
    - The spec (a) leg–leg table.
    - A cantilever 10 cm inside a room wall in (d), in both spec and lean. The overlap barrier contributes 224 of
      its L = 228, so this restart is far from competitive (the MAP has L = 3.26).
  - Verified candidates: 16 → 19 of 48.
- **spec (a):** the MAP is back to a bridge pair, lowest slab bottom 1.063 m, with 3 verified restarts instead of 1.
  It still has two overhead structures, so the geometric check still fails.
- **lean (a):** the MAP is a table, bottom 1.062 m (truth 1.05 m). The geometric check passes; overlap rejects 1 → 0.
- **spec / lean (d):** same grounded-box MAP, still REJECT; overlap rejects 5 → 3.
- **spec (b), (c):** unchanged. (c) is EMPTY, with 10/10 real walks EMPTY.
- **Not done:** no tuning, no SVGD rerun, no cluster, no spec change. The direction and the 5 decisions stay with the
  user.


### Overlap tolerance and support–support barrier (parent decision, revised, 2026-12-03)

**Decision** (revises the zero-overlap reject above).
- Why: the old COS generator has no overlap check at all (`cos/synth.py`), and static MuJoCo world boxes do not collide
  with each other. A few mm of interpenetration between obstacle boxes is neither a physics problem nor visible. A zero
  tolerance was stricter than COS and turned scenes that pass verify into FAIL: lean (b) restarts 0/1, with 0.42 /
  3.5 mm overlap and m_clear about 10 cm.
- `finalize` rejects only an overlap deeper than 1 cm, the same scale as the < 1 cm verify shrink. This applies to
  every box pair `overlaps()` checks. The scene's max overlap is logged.
- The overlap barrier (ε_o = 5 mm, γ = 1e4) is extended to support–support pairs inside one structure (table legs,
  bridge posts). A slab and its own supports stay excluded.
- Steps stay at 200; the step count is a tuning item.

**Implementation** (conformance R10, R11).
- `stage2.OVERLAP_TOL = 0.01`. `finalize` calls `overlaps(allb, tol=OVERLAP_TOL)` and records `overlap_max` (the
  deepest overlap over the checked pairs, 0 if none) and `overlap_tol`. `overlaps()` keeps its strict 0.1 mm default
  for the self-checks.
- The checked pairs are unchanged:
  - each structure box against the boxes of other structures, the room walls and the distractors;
  - the supports of one structure against each other.
- `stage2.overlap_barrier`: the pair mask is now "distinct structures, or both boxes are supports". It is per scene,
  because the support flags are per scene.
- The soft same-structure support term (`overlap()`, margin 0, in R_phys) is removed; the barrier replaces it.

**Self-check: 18/18 PASS** (`~/nat_data/pfgen/v2/selfcheck.json`).
- REV.overlap_barrier_margin, new case: a table with a slab 3.1 cm deep along the path (narrower than 2·HMIN) on legs
  of 2.05 cm.
  - Its two leg–leg pairs, each at sep −20.0 mm, give 2·(25 mm)² = 1.25e-3, equal to the leg-pairs-only reference.
  - The four slab–leg pairs (sep 0) are excluded.
  - ∂/∂hu < 0, so the gradient widens the table.
  - The earlier cases are unchanged: 3 mm gap 4.0e-6, 10 mm gap 0, slab with its own posts 0, 2 mm from a wall 9.0e-6.
- REV.overlap_tolerance_1cm (new):
  - two grounded structures beside the walk overlapping by 5 mm pass `finalize`'s overlap check, with overlap_max =
    5.0 mm;
  - by 15 mm they fail it, with overlap_max = 15.0 mm and one offending pair;
  - two legs of one structure overlapping by 5 mm pass at 1 cm and fail at the strict 0.1 mm default.

**Regression check** (`~/nat_data/pfgen/v2/unit_{spec,lean}_tol`).
- Same command and limits as above. Peak RSS 4.4 / 3.3 GB; wall clock 8.3 / 5.8 min.
- These unit cases are weak (Neon §5), so this is a regression check, not a result.
- Terms used below:
  - "verify-passed": the 100 Hz verify passes after the shrink, and thick_ok holds.
  - "accepted": every check passes, including the overlap check and the explanation re-check after a shrink. The
    earlier tables call this column "verified".

Compact view, one column per state:

| config | case | before | after fixes | after overlap barrier | after tolerance |
|---|---|---|---|---|---|
| spec | (a) | REJECT ✗; bridge, bridge, bottom 1.146; thick 3, overlap 0 | REJECT ✗; cantilever, cantilever, bottom 1.087; thick 0, overlap 2 | REJECT ✗; bridge, bridge, bottom 1.063; thick 0, overlap 2 | REJECT ✗; bridge, bridge, bottom 1.062; thick 0, overlap 1 |
| spec | (b) | REJECT ✓; grounded; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 0 |
| spec | (c) | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 |
| spec | (d) | REJECT ✓; θ* = ∅; thick 0, overlap 0 | REJECT ✓; grounded; thick 0, overlap 5 | REJECT ✓; grounded; thick 0, overlap 3 | REJECT ✓; grounded; thick 0, overlap 3 |
| lean | (a) | REJECT ✓; bridge, bottom 1.137; thick 2, overlap 0 | REJECT ✓; bridge, bottom 1.063; thick 0, overlap 1 | REJECT ✓; table, bottom 1.062; thick 0, overlap 0 | REJECT ✓; bridge, bottom 1.076; thick 0, overlap 0 |
| lean | (b) | REJECT ✓; grounded, grounded; thick 3, overlap 0 | FAIL ✗; —; thick 0, overlap 8 | FAIL ✗; —; thick 0, overlap 8 | REJECT ✓; grounded, grounded; thick 0, overlap 4 |
| lean | (c) | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 | EMPTY ✓; —; thick 0, overlap 0 |
| lean | (d) | REJECT ✓; grounded; thick 6, overlap 0 | REJECT ✓; grounded; thick 0, overlap 5 | REJECT ✓; grounded; thick 0, overlap 3 | REJECT ✓; grounded; thick 0, overlap 3 |

Full row, after tolerance:

| config | case | | outcome | geometric | dmargin (MAP) | cands dmargin > 0 | thick_ok rejects | overlap rejects | accepted / all-off / restarts | MAP topology | slab bottom (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| spec | (a) | after tolerance | REJECT | False | 0.000 | 0/8 | 0 | 1 | 4 / 0 / 8 | bridge, bridge | 1.062 |
| spec | (b) | after tolerance | REJECT | True | 0.000 | 6/8 | 0 | 0 | 8 / 0 / 8 | grounded | — |
| spec | (c) | after tolerance | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| spec | (d) | after tolerance | REJECT | True | 0.000 | 1/8 | 0 | 3 | 2 / 0 / 8 | grounded | — |
| lean | (a) | after tolerance | REJECT | True | 0.000 | 2/8 | 0 | 0 | 5 / 0 / 8 | bridge | 1.076 |
| lean | (b) | after tolerance | REJECT | True | 0.000 | 0/8 | 0 | 4 | 2 / 0 / 8 | grounded, grounded | — |
| lean | (c) | after tolerance | EMPTY | True | — | 0/0 | 0 | 0 | 0 / 0 / 0 | — | — |
| lean | (d) | after tolerance | REJECT | True | 0.000 | 1/8 | 0 | 3 | 2 / 0 / 8 | grounded | — |

**Overlap histogram of the verified candidates.**
- Scope: candidates that pass the 100 Hz verify (after shrink) and thick_ok, from the 48 restarts of (a)/(b)/(d), spec
  + lean. (c) has no candidates.
- Value: the scene's deepest overlap over the pairs `overlaps()` checks. "0" means < 0.1 mm; the bins are inclusive
  at 5 and 10 mm.
- `fix_review/regress_table.json` → `_overlap_hist`.

| state | config | verify-passed | 0 | 0–5 mm | 5–10 mm | > 10 mm | max (mm) | accepted |
|---|---|---|---|---|---|---|---|---|
| after fixes | spec | 14 | 11 | 0 | 0 | 3 | 121.0 | 11 |
| after fixes | lean | 8 | 5 | 0 | 2 | 1 | 122.2 | 5 |
| after fixes | **all** | 22 | 16 | 0 | 2 | 4 | 122.2 | 16 |
| after overlap barrier | spec | 15 | 13 | 0 | 1 | 1 | 100.9 | 13 |
| after overlap barrier | lean | 9 | 6 | 2 | 0 | 1 | 100.6 | 6 |
| after overlap barrier | **all** | 24 | 19 | 2 | 1 | 2 | 100.9 | 19 |
| after tolerance | spec | 15 | 13 | 0 | 1 | 1 | 100.9 | 14 |
| after tolerance | lean | 10 | 7 | 2 | 0 | 1 | 100.6 | 9 |
| after tolerance | **all** | 25 | 20 | 2 | 1 | 2 | 100.9 | 23 |

- After tolerance, the 5 verified candidates with overlap > 0:
  - 0–5 mm: lean (b) restarts 0 / 1, two grounded boxes, 0.42 / 3.47 mm. Accepted.
  - 5–10 mm: spec (a) restart 7, a table pair, 7.68 mm leg–leg. Accepted.
  - > 10 mm: spec / lean (d) restart 5, a cantilever 10.1 cm inside a room wall (L 228 / 227; the MAP has
    L 3.26 / 3.15). Rejected.
- Accepted: 19 → 23 of 48. The only verified candidates not accepted are the two > 10 mm ones.

**Notes.**
- **lean (b): FAIL → REJECT**, the checkpoint-A outcome.
  - The MAP is restart 0: two grounded boxes, 0.42 mm overlap, L 8.91. Restart 1 (3.47 mm, L 10.73) is also
    accepted.
  - The geometric check passes: both boxes stand on the line, inside the true pillar's footprint.
  - REJECT reason: coverage, c̄ = 0.182, as at checkpoint A.
  - Both restarts are the same as in the barrier run (same L, same overlap). Grounded boxes have no supports, so
    neither change touches them.
  - The other six restarts fail verify (by 12 cm).
- **Leg–leg overlaps after the support–support barrier.**
  - spec (a) restart 7 (7.68 mm, now accepted): the overlap does not come from the optimiser.
    - In Stage 2, its legs touch exactly (sep = 0; barrier 4 × 2.5e-5 = 1e-4).
    - In `finalize`, verify then shrinks the table's +u face by 7.68 mm. The legs on that side move with the face
      (review fix 7) into the opposite legs.
    - So any shrink of a table whose legs touch creates a leg–leg overlap equal to the shrink. A shrink is < 1 cm by
      construction, so the 1 cm tolerance always admits it.
  - Flag (a property of the leg parametrisation; not changed):
    - Legs touch exactly whenever the leg size is clamped at half the slab: lu = 0.5·hu when s7 ≥ 0.5·hu − HMIN.
    - There, sep = 2hu − 4lu ≡ 0, and its gradient with respect to hu and s7 is 0. The barrier becomes a flat
      γ·2.5e-5 = 0.25 per touching pair that the optimiser cannot remove.
    - spec (a) restarts 3 / 7 (two tables each) pay +1.00 in L: 17.07 → 18.07 and 17.22 → 18.22.
    - This changes the ranking, not the scene. Their MAP (restart 2, a bridge pair) is unchanged.
  - The narrow tables (hu < 2·HMIN) in restarts that fail verify still overlap by 10–17 mm: lean (b) restarts 3 / 7,
    and spec / lean (d) restart 3.
    - Their barrier is 5e-4 to 1e-3 (γ times that: 5–10), small next to their clearance-barrier terms (L 1800–10000).
    - After 200 steps the overlap is about the same (spec (d) restart 3: 14.70 → 14.59 mm).
- **lean (a): MAP table → bridge** (restart 6, bottom 1.076 m; truth 1.05 m). The geometric check passes.
  - Restart 6 is unchanged (L 16.95).
  - The former MAP, restart 7 (a table), now ends at L 17.08 instead of 16.92, with overlap barrier 0 at the end.
    Inference, not checked with a history: the leg barrier changed its optimisation path.
  - Accepted: 4 → 5. Restart 3, a table, now passes verify.
- **spec (a):** same MAP (bridge pair, bottom 1.062 m), still a geometric fail with two overhead structures.
  - Overlap rejects 2 → 1: restart 7 is now accepted; restart 5 (a cantilever pair, 30 mm) also fails verify.
- **spec / lean (d):** same grounded-box MAP, still REJECT; 3 overlap rejects, all > 1 cm.
- **spec (b), (c):** unchanged. (c) is EMPTY, with 10/10 real walks EMPTY in both configurations.
- **Overlap rejects over (a)/(b)/(d): 16 → 11.** Rejects where the overlap is the only reason: 5 → 2 (the (d)
  cantilever in a room wall, spec and lean).
- **Not done:** no tuning (steps stay 200), no SVGD rerun, no cluster, no spec change. No more stage2 polishing until
  the user picks the direction. The direction and the 5 decisions stay with the user.
