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
