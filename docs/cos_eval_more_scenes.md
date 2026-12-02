# Evaluation on more scenes: pre-registration (eval-more-scenes)

Status: **PRE-REGISTERED**. Committed before the first Tier 1 job. Any later change is logged in §9 with a reason and a timestamp.

The plan executes Gemini Neon's evaluation plan (`files/humanoid-protection/eval-plan/gemini_neon_eval_plan.md`, Tiers 0–3)
for the W10 "cosC loop", with **no training**. Every arm uses an existing checkpoint. It also adds the four measurement blocks
the user requested on 2026-12-02 (§4.6–4.9). Items that would need training are dropped and listed in §8.

## 1. The system under test and the code

- **cosC loop (W10).** Flow-matching whole-body planner: 2 s chunks of 21 keyframes at 10 Hz, K = 4 samples, replanned every
  1.0 s, CFG 2, soft RTC (`--rtc 1`). Geodesic local-goal guide with 0.25 m inflation and walking band 0.35–1.0 m.
  ChunkScorer picks the candidate with the best clearance. Catmull-Rom upsampling to 50 Hz feeds the BlinkMimic unified
  tracker: the 34.4 kg G1, whose obstacle contact goes only through the 35-primitive proxy.
- **Harness.** The colleague's `tools/e5_closed_loop.py` (rss-e5 patch), copied on the cluster as `~/blinkmimic_eval`,
  branch `e5-eval` (not pushed). It gets opt-in fixes (a)–(i) (`docs/e5_harness_issues.md`); all flags off = W10. Also
  `tools/e5_score_shared.py` (one scorer for both simulators), `tools/e5_selfcol.py`, `tools/e5_extra_metrics.py`,
  `tools/e5_motion_audit.py`, and `e5eval/*` (run lists, sbatch).
- **mjlab side.** This branch: `scripts/eval_per_scene.py --export-qpos` (per-episode qpos plus harness flags, opt-in),
  `scripts/evalmore_bank.py` and `hpc/evalmore_{deploy,ppo,bank}.sbatch`.
- **New runs use:** `--fix_quat --fix_contact_mask --geo_bounds scene --geo_near geodesic --rng scene --save_ref`.
  - Explicit-scene rows (g) on every non-COS set and on COS-bal; per-scene goal radius, bounds and time limit as in §3.
  - The W10 loop flags are unchanged: `--mode planner --rtc 1 --dt 1.0 --guide geodesic --geo_inflate 0.25 --score_batch 8000`.
  - One scene-keyed sampling seed (7) per (planner, tracker) pair, so common random numbers hold across arms and shards.

## 2. Tier 0 results that condition this registration (measured before registering)

- **Gate 0 (fixes on/off on test-200, cosC_s0 × unified_s0, seeds 7/8 × 0.15/0.30):**
  - My clone with all flags off reproduces W10: per-scene mean clean 79.2% vs W10 server 77.6%, paired Δ +1.6 pp
    [−1.9, +5.0].
  - Per-scene agreement with the server runs is 71–83%. That equals W10's own seed-to-seed agreement (70–82%): the loop is not
    run-to-run deterministic, and a per-scene outcome flips about as often as under a new sampling seed.
  - All fixes on vs off: +2.1 pp [−1.4, +5.8], not significant. No single fix moves clean by more than 2 pp.
  - Crawl-safe fall rule: clean_strict = clean_c4 on test-200, so no false falls.
  - No `nconmax` overflow in 20 runs (max 1,144 of 51,200 contacts).
  - Conclusion: the fixes are safe to use, and W10's numbers were not an artefact of the bugs.
- **Overlap audit vs tablegap_v1 (the PPO / v1 training bank):**
  - CAT 384 is entirely tablegap_v1 scenes (37 original_cat, 200 generic_clutter, 80 procedural_cat, 27 published_cat,
    40 furniture), so it is in-distribution for PPO and for the v1 shards in every planner.
  - E4 72: separate planning bank (planning_v1), near-ID.
  - Table-band 64: the 16 forward-protected table-edge scenes are in tablegap_v1 (ID); the 48 table-band passages are not
    (near-ID). Their regenerated fields are byte-identical to the original bank.
  - Procedural: new, OOD for every arm.
- **PPO self-collision (for fairness of the self-collision metric).**
  - COMBO_FIX, V7r and C3 were trained and are evaluated with `hand_body_contact = true`. Their simulator has physical
    contact pairs hand↔thighs/shins, hand↔torso/head/other arm/other hand, shin↔shin and foot↔shin/foot (penalty −10).
  - The BlinkMimic E5 robot has no self-collision at all (g1_constants: "Self-collisions disabled"; unified mode gives
    the proxy only obstacle contact).
- **Proxy self-penetration needs calibration.** The 35-primitive proxy's envelopes (for example the 10.3 cm hand spheres)
  overlap during neutral human walking: 81% of LAFAN1 walk frames (99.6% of 10 s windows) flag a > 1 cm overlap. The
  metric is therefore reported raw (as specified) and calibrated per pair on LAFAN1 neutral walking (§4.7). The
  calibration is fixed before any Tier 1 result is read.

## 3. Scene sets (frozen manifests on the cluster under `/l/users/konstantin.smirnov/cos/e5_eval/`)

| Set | Scenes × starts | Source and construction | E5 / PPO time limit | ID / OOD |
|---|---|---|---|---|
| CAT 384 | 384 × 2 (768) | the C4 384 with their fixed `eval384` starts; exact collision cuboids | min(mjlab, cap): 70 s @0.15, 35 s @0.30, 21 s @0.50 | ID for PPO and the v1 shards; OOD for the COS data and the BlinkMimic tracker |
| E4 72 | 72 × 2 (144) | planning_v1 (u-trap, early-turn, table-gap), fixed `evalE4` starts; field worlds: goal radius 0.5 m | same cap | near-ID for PPO / v1; OOD for COS / BM |
| Table-band 64 | 64 × 2 (128) | 48 table-band passages + 16 forward-protected table-edge scenes; standing default pose at the spec start (yaw ± 0.10 rad, xy ± 3 cm per start) | same cap | 16 ID, 48 near-ID for PPO / v1 |
| Procedural 120 | 120 × 2 (240) | 5 archetypes × 24 corridor scenes (duck bar, hurdle, slit, hand counter, crawl tunnel). Ranges = union of the COS family p5–p95 and Neon's Param-120; hurdle top 0.15–0.35 m (user). Standing start; CAT x-plane goal (0.30 m); room = corridor with perimeter walls. The crawl tunnel is **flagged** (the unified robot has no hand/knee floor contact) and reported separately. | 25 s (Neon) | OOD for all |
| COS-bal | 182 × 2 (same start) | held-out test-split takes (sha1(take) % 100 < 10), test-200 rules (verified, SONIC-tracked and clear, chord ≤ 2.5 m), not in test-200, test-B scenes last, distinct windows, ≤ 2 per take, ≤ 40 per family, seed 2. Counts: arms_in 40, arms_raised 40, arms_tucked 40, multi 40, sideways 10, duck 8, detour 3, high_step 1, crawl 0. C4 corridor geometry (cos_bank) for both simulators; start = the plan's first frame (as C4). | 20 s | ID for COS planners and the tracker |
| test-200 | 200 | W10 bridge: (i) raw W10 rows with fixes off (continuity) and on; (ii) the C4 corridor geometry for PPO parity | 20 s | contaminated by W0–W10 iteration; bridge only |

COS-bal is **not** Neon's COS-Bal-360. E7's sets point to server-only folders and contain no feasible crawl scenes. The
held-out takes hold only 3/9/44 duck/detour/sideways-type windows that satisfy the rules, and no crawl or high_step
beyond 1 scene. Vertical families are therefore evaluated on the procedural set (duck bar, hurdle, crawl tunnel) and on
the 5 high_step + duck scenes of test-200. They are **not** on COS-bal, and P4 is re-scoped accordingly (§6).

Time-limit rule: the mjlab harness uses episode_length × clamp(0.525/v, 1, 5.25) control steps (CAT-type 1000 → 70 s at
0.15 m/s; room-type 4000 → 280 s). A common cap of the CAT-type limit is pre-registered for CAT 384 / E4 / Table-band (E5 cost).
**Every arm is scored by the shared scorer with the same cap.** PPO is also reported with its native limits as a
sensitivity row, together with the share of PPO clean episodes that finish after the cap.

## 4. Metrics (one scorer for both simulators: `tools/e5_score_shared.py`)

1. **Rules** (per episode, up to the scene's limit):
   - goal: pelvis and both ankle-roll bodies within goal_r of the goal before leaving bounds;
   - contact: exact 35-primitive proxy separation < 0 before the goal;
   - failure: E5 tracker failure, or the PPO fall termination;
   - fall: physical, pelvis < 0.40 m or tilt > 60°, crawl-safe;
   - clean: goal and none of the above before it.
2. **5-way partition:** clean | contact_traversal | contact_fail | fall_fail | timeout.
3. **Contact detail:** region of first contact (hands / arms / trunk / head / legs / feet), hand contact, max penetration,
   contact duration.
4. **Clearance:** p10 / p50 of the whole-body and hand minimum clearance on **commonly-clean scenes** (paired).
5. **Efficiency:**
   - paired time-to-goal on commonly-clean scenes;
   - clean-SPL, with L* = 2D geodesic at 0.15 m radius in the 0.35–1.0 m band;
   - progress at timeout.
6. **Attribution** (E5, from the commanded 50 Hz reference):
   - planner-caused contact: the reference clearance is < 0 before the first robot contact;
   - tracker-caused contact: otherwise;
   - replan-boundary contacts: within 0.30 s after a replan;
   - all_samples_collide and plan_ms from the harness.
7. **Self-penetration (user).**
   - Pairwise over the 35-primitive proxy. Excluded pairs: the same body, and bodies ≤ 3 joints apart in the kinematic tree
     (adjacent links overlap by construction).
   - Two rules, both reported:
     - **raw**: any pair deeper than 1 cm. This is the user's rule. It flags 81% of LAFAN1 neutral-walk frames, mostly
       hand sphere vs hip/thigh capsules and torso box vs elbow/wrist, so it is saturated.
     - **calibrated** (primary): any pair deeper than 1 cm + that pair's 99.9th-percentile depth in LAFAN1 neutral
       walking (144,776 frames; `audit/selfcol_walk_calibration.json`, sha256 prefix 60c913425349fa0b). It is fixed now, before Tier 1.
   - Reported per episode: self-penetration yes/no, max excess depth and duration, worst pair.
   - Computed for the robot rollout, the commanded reference, and the human motions M of the COS scenes.
   - PPO's simulator models hand–body and leg–leg contact; E5's models none. The comparison is reported with that caveat.
8. **Hurdle crossing (user).** Per scene with a low floor box on the start→goal chord (high_step, the procedural hurdles):
   - box top height; legs/feet minimum separation; foot apex over the box;
   - each for the robot, the commanded reference, the human M and its SONIC-tracked version;
   - every K = 4 candidate chunk at each replan (`--save_cands` on the hurdle subsets);
   - the oracle (human route) outcome.
   - **Attribution of each failed hurdle episode:**
     - planner: no candidate's legs/feet clear the box at the crossing replans;
     - selection: some candidate clears but a colliding one is chosen;
     - tracker: the commanded reference clears but the robot touches.
   - The guide is reported as a factor. Its band (0.35–1.0 m) ignores boxes below 0.35 m, so chord and geodesic give the
     same path over a hurdle; this is shown by a `--guide chord` run on the hurdle subsets.
9. **Irrelevant upper-body motion (user).**
   - Over frames whose whole-body clearance to every box is > 0.5 m (≥ 1 s needed), in the pelvis heading frame: mean
     hand speed, peak hand height above the pelvis, and the share of frames with a hand > 0.35 m above the pelvis.
   - For robot, reference and M. A motion is "gesture-like by motion" when hand speed or peak height exceeds the 99th
     percentile of LAFAN1 neutral-walk windows.
   - Per source dataset (AMASS, LAFAN1, EMBER, PHUMA subsets), on 200 random verified scenes each.
   - Multilingual name check (English / German / French / Spanish / Italian gesture, game, dance and combat stems, plus
     PHUMA `game_motion`) on clip id + member path + subset.
   - Reported: the share of test-200 and COS-bal scenes that are gesture-like by name, by motion, or either.
10. **Naturalness (user).** On the robot, the commanded reference and M (oracle runs = the natural reference):
    - foot skating: horizontal foot speed while the foot's lowest point is < 3 cm;
    - joint and root jerk (RMS of the third difference);
    - replan discontinuities: pose and velocity jump at each re-stitch vs elsewhere, and their correlation with the
      robot–reference joint error at that moment;
    - share of leg-joint power above 5 Hz (the Nyquist of 10 Hz keyframes) and the gait peak frequency;
    - step period median and CV.
    - Purpose: split the unnaturalness into planner output, 10 Hz keyframes + spline stitching, and tracker.

## 5. Statistics

- **Unit:** the scene. Binary outcomes are averaged within a scene over model pairs, starts and (for pooled numbers) speeds.
- **Paired bootstrap 95% CI**, 10,000 resamples. COS sets resample mocap takes (clustered); other sets resample scenes.
- **k/6** model pairs with Δ > 0, plus min–max over the pairs.
- **Holm** over the primary family {P1, P2, P3, P5, P6a}; **Benjamini–Hochberg** (q = 0.05) over the secondary contrasts
  (per family, E4, Table-band, procedural, P7–P11).
- Speeds are always shown separately (0.15 / 0.30) with the interaction Δ₀.₃₀ − Δ₀.₁₅.
- ID/OOD status per set and arm in every caption (§3).
- Power: COS-bal has 182 scenes (not 360). Within-architecture MDE is ≈ 3–4 pp, within-tracker ≈ 6 pp, cross-paradigm ≈ 8 pp.

## 6. Predictions, pass rules and falsifiers (from Neon §5; adapted)

Planners are the W10 checkpoints `lf_{cosC,wsC,nocfC,v1C}_s{0,1}`, not E7 retrains. Model pairs are 2 planner seeds × 3
unified tracker seeds = 6. "cosC" in the table means that W10 checkpoint.

| ID | Contrast and set | Prediction | Pass | Falsifier → action |
|---|---|---|---|---|
| **P0** gate | COMBO_FIX plan-off: mjlab native vs mjlab with the E5 simulator's engine parameters (timestep 5 ms × 4 substeps, implicitfast, Newton 100/50, pyramidal cone, tolerance 1e-6, E5 floor/foot contact and friction, E5 body inertials), keeping the policy's own PD actuator; COS-bal 50-scene slice + full COS-bal, both speeds | \|Δ\| ≤ 1.5 pp | \|Δ\| ≤ 2.0 pp (point estimate; CI reported) and per-scene agreement ≥ min(90%, native run-to-run agreement − 3 pp) | fail → cross-simulator contrasts (P5, P6b, P10) are reported only with the calibration delta and flagged; same-simulator claims are unaffected |
| **P1** primary | cosC − wsC, COS-bal (all; vertical subset not available) | +5 to +10 pp | Δ ≥ +5 pp, Holm p < 0.05, 6/6 pairs > 0 | CI includes 0 or < +3 pp → H1 vs SWAP fails on balanced held-out COS |
| **P2** primary | cosC − nocfC, COS-bal (all; non-saturated families) | +1.5 to +3.5 pp | Δ ≥ +2.5 pp, Holm p < 0.05, ≥ 5/6 pairs | < +2 pp or CI includes 0 → drop "Eq. 3 drives closed-loop gains" |
| **P3** primary | cosC − v1C, COS-bal and test-200 | COS-bal +4 to +10 pp; test-200 +3 to +7 pp | COS-bal Δ ≥ +4 pp, Holm p < 0.05, 6/6 | CI includes 0 → COS adds no closed-loop value |
| **P4** re-scoped | vertical recovery: cosC and oracle on the procedural duck bar / hurdle (n = 24 each; crawl flagged) and the test-200 high_step (5) / duck scenes | oracle ≥ 80% where defined; cosC ≥ 50% on duck bars, < 30% on hurdles (W10: 0/5 high_step) | reported with Wilson CIs; hurdle failures attributed (§4.8) | cosC < 40% on duck bars → pause Tier 2, inspect attribution |
| **P5** primary | cosC + BM vs COMBO_FIX plan-off and V7r, COS-bal | vs plan-off +3 to +10 pp pooled (0.30 > 0.15) | Δ ≥ +5 pp, Holm p < 0.05; vs V7r CI > 0 | CI includes 0 or 0.15 m/s loses by > 3 pp → state the regime split |
| **P6a** primary | cosC − v1C, CAT 384 (same tracker) | −1 to +4 pp | non-inferiority: CI lower bound > −3 pp | < −3 pp → COS causes forgetting on CAT |
| **P6b** sec. | cosC + BM vs plan-off; C3 + cosC vs plan-off, CAT 384 | cosC + BM 55–70% | diagnostic: C3 + cosC − plan-off CI lower > −3 pp | cosC + BM < 50% → BlinkMimic fails off-mocap (limitation, stated prominently) |
| **P7** sec. | E4: cosC (geo) vs cosC (chord) vs v1C (geo) vs plan-off | geo − chord +15 to +30 pp; cosC − v1C 0 to +5 pp | cosC − v1C CI lower > −4 pp | cosC (geo) < 50% → report the failure mode |
| **P8** sec. | Table-band: cosC vs wsC, v1C, plan-off; geo_inflate 0.25 vs 0.12 vs chord (Tier 0.4 check, 1 pair) | cosC 55–80%; cosC − wsC +4 to +10 pp | cosC − wsC CI > 0 or hand-contact drop ≥ 5 pp | cosC worse than v1C / plan-off by > 8 pp → check inflation sealing (0.12 m run) |
| **P9** sec. | Procedural: cosC vs wsC, v1C, nocfC, plan-off, V7r | cosC − wsC +5 to +15 pp; cosC − plan-off +5 to +20 pp | both CIs > 0 | advantage gone → COS overfits COS box statistics |
| **P10** sec. | cosC + BM vs C3 + cosC, COS-bal | +5 to +15 pp; fewer tracker-caused contacts | CI > 0 | < +3 pp / n.s. → oracle tracker precision does not transfer |
| **P11** sec. | cosC on COS-bal at 0.30: (i) 100 ms async replan freeze, (ii) 20 ms action latency + async, (iii) 40 ms latency; 3 model pairs | drop ≤ 4 pp at 20 ms + async; 10–18 pp at 40 ms | drop ≤ 5 pp under 20 ms + 100 ms async | > 8 pp → the synchronous loop is optimistic; report the async number in the main text |
| **H3 curve** (3C) | fixed cosC planner with weaker trackers (b2_sall no-anchor, b2_sall_AR it 2000, b2full_AR 13k), COS-bal 0.30 | clean falls monotonically with oracle tracking error | monotone (Spearman > 0) | non-monotone → H3 does not hold closed-loop |
| **0.50 m/s** (3A) | cosC, wsC, v1C (6 runs each) + plan-off (flagged OOD) on COS-bal | cosC − plan-off grows with speed | reported | — |
| **User M1** | hurdles: per-scene attribution table | planner-caused majority (no candidate lifts the foot) | reported | — |
| **User M2** | self-penetration (calibrated) of robot / reference / M per arm | E5 robot > PPO robot (no self-collision in BM) | reported | — |
| **User M3** | gesture-like share of test-200 by name / motion; per-source statistics | ≈ 10–15% by name, all PHUMA game_motion | reported | — |
| **User M4** | naturalness: reference vs M vs robot; oracle as the natural reference | reference: higher replan velocity jumps and lower > 5 Hz power than M; robot skating higher in planner runs than in oracle runs | reported | — |

The Tier 1 checkpoint gate (Neon, hour 18) is: interim tables for P1–P6 with CIs, reported to the parent chat. Tiers 2–3
continue unless a gate fails (P0 fail → only the cross-simulator claims are flagged; P4 duck bar < 40% → pause Tier 2).

## 7. Arms and run order (Neon's tiers; CAT 384 and E4 early)

- **E5 arms** (6 model pairs × 2 speeds = 12 runs each unless noted):
  - cosC, wsC, v1C;
  - nocfC where Neon lists it (COS-bal, test-200, Table-band, procedural);
  - cosC `--guide chord` (3 pairs × 2 speeds) on COS-bal, E4 (12), CAT 384, Table-band, procedural;
  - oracle human route (3 tracker seeds × 2 speeds) on COS-bal and test-200.
- **mjlab arms**, all with `--export-qpos`, scored by the shared scorer:
  - COMBO_FIX plan-off and V7r (2 speeds, both starts) on every set;
  - C3 + cosC_s0 (3 C3 seeds) on COS-bal, CAT 384, test-200 (Table-band, E4 secondary).
- **Order:**
  - Tier 0: done (§2), plus the P0 diff and run, and the Table-band inflation check.
  - Tier 1: CAT 384 and E4 first, then COS-bal (E5 + mjlab + oracle), then the test-200 bridge.
  - Tier 2: Table-band, procedural (+ hurdle candidate runs).
  - Tier 3: 0.50 m/s, P11, H3 curve, paired videos.
- **Cluster:** ws-ia, at most 2 running jobs shared with the video delegate (which has priority); memory ≤ 40 GB per job;
  several runs per GPU job via run lists.

### 7.1 The "before" row: exact reproduction of the unchanged W10 system

A separate natural-motion effort (inference fixes, data cleaning, planner and tracker retrains) uses the Tier 1 numbers of
this registration as its "before" row. They are reproduced exactly from:
- **Code:** `~/blinkmimic_eval`, branch `e5-eval`. Tier 1 runs started at `f9b77b4` or `cbd0ded`; the first line of each
  run log prints the commit (`code=...`). The closed loop is the same at both commits: `cbd0ded` only adds the opt-in
  `--dump_model`. The job scripts are committed at `253a45a`. Run with `e5eval/runlist.sh LIST` (or `e5eval/run.sh` for one line).
- **Run lists (frozen):** `/l/users/konstantin.smirnov/cos/e5_eval/lists/t1_*.txt`. Each line holds the run name, planner
  path, tracker path, speed, seed, scene manifest and flags.
- **Planners:** `/l/users/artem.voronov/rss_exp/e1/train_lf/{cosC,wsC,v1C,nocfC}_s{0,1}/train/planner.pt` (p0, p1).
- **Trackers:** `/l/users/artem.voronov/rss_exp/e5/tracker/unified_s{0,1,2}/ckpt_007000.pt` (t0, t1, t2).
- **Model pairs:** the 6 pairs p{0,1} × t{0,1,2}.
- **Seed:** 7 for every run, keyed per scene (`--rng scene`).
- **Loop flags:** `--mode planner --rtc 1 --dt 1.0 --guide geodesic --geo_inflate 0.25 --score_batch 8000`.
- **Harness fixes:** `--fix_quat --fix_contact_mask --geo_bounds scene --geo_near geodesic --rng scene --save_ref`.
  These are bug fixes in the harness, not changes to the system. Gate 0 measured them as n.s. on test-200 (§2).
- **Scorer:** `tools/e5_score_shared.py` with `--cap_s` per §3 and the self-penetration calibration file
  `audit/selfcol_walk_calibration.json` (sha256 prefix 60c913425349fa0b).
- **Checkpoint hashes:** `audit/ckpt_sha256.txt`, written by the first analysis job, so a later overwrite of a colleague
  checkpoint can be detected.

## 8. Dropped (need training) or not available

- cosC-pure.
- E7-retrained planners: none exist on the cluster (`rss_exp/e7` holds data bundles and test sets only).
- A second plan-off seed.
- COS-Bal-360's 40 crawl and 40 high_step scenes: the held-out take pool does not contain them (§3).

## 9. Change log

- 2026-12-02 — registered (6a382b6).
- 2026-12-02 — §7.1 added: the exact commit, run lists, checkpoints, seeds and flags of the Tier 1 "before" row (records only, nothing changed).
