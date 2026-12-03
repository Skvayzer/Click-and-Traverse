# COS natural motion (S0-S4): pre-registration and log

Goal: the G1 whole-body obstacle-avoidance system (COS flow planner + BlinkMimic tracker, closed loop) moves naturally
without losing collision-free success. Plan: Gemini Neon's fix review (`eval-plan/gemini_neon_fix_review.md`) plus our own
fixes; the PI authorised training for S3 and S4 only. Everything below is written BEFORE the runs it describes; numbers
measured later are appended under "Log" with paths, never edited into the predictions.

Frozen baseline "W10 cosC loop" (never overwritten): planner cosC (E1, `rss_exp/e1/train_lf/cosC_s{0,1}`), 2 s chunks of 20
keyframes at 10 Hz, K = 4 samples (2 at +-90 deg), score `min_clear.clamp(max=0.10) - 0.02*|sin(offset)|`, replan every
1.0 s, soft RTC, cfg 2.0, Catmull-Rom to 50 Hz; tracker BlinkMimic unified (`rss_exp/e5/tracker/unified_s{0,1,2}`).
Test-200: 80.8 % C4-clean (re-run 84.5 % at 0.30 m/s, 79.5 % at 0.15 m/s).

## Key findings so far (updated at each gate)

1. **The tracker already filters the reference replan jump, so stitching does not cause the unnatural look** (gate S1,
   val-R, 2026-12-02). Under W10 the reference pelvis velocity jumps 0.32 m/s at each replan, but the robot's jumps only
   0.061 m/s. The stitching fixes cut the reference jump by 70-78 %, while the robot's moves at most 15 %. The measured
   sources of unnatural motion are self-penetration (robot ~1.0 s per episode) and tracker jerk (arm ~208 rad/s^3). The
   weight is therefore on S4 (tracker smoothness + self-collision) and on S3's self / skate losses. The history prefix
   (stitching B2) stays in S3 because it is already coded, but it is not expected to move robot naturalness.
2. **The best-of-K naturalness terms trade success for naturalness** (val-R): w_self etc. cut robot self-penetration
   time by ~55 % and arm jerk / skate by 10-20 %, at -2 to -7 pp C4-clean. No config passed the pre-registered
   eligibility, so S1 failed and the full loop keeps W10 base inference. A post-hoc test-200 row measures the trade-off.

Code: CAT branch `feature/cos-natural-motion` (this repo); BlinkMimic harness on the cluster clone `~/blinkmimic_nat`
branch `nat-motion` (local only, never pushed). Outputs: `/l/users/konstantin.smirnov/cos/natural/`; local data builds
mirror `/l/users/konstantin.smirnov/cos` under `~/nat_data` (paths mapped 1:1).

## Metrics (all stages)

Closed loop (shared scorer `tools/e5_score_shared.py` of the eval-more-scenes harness, its flags `--fix_quat
--fix_contact_mask --geo_bounds scene --geo_near geodesic --rng scene`):
- C4-clean success (reached, no contact, no fall); variant "C4-clean+self": also fails on robot self-collision
  (35-primitive proxy, non-adjacent pairs, calibrated rule).
- naturalness (`tools/e5_extra_metrics.py`): height-weighted planted-foot skating of robot and reference (sole-centre
  rule of a2058b3), arm / leg / all-joint jerk (mean |d3q/dt3|), replan pelvis velocity jump (max |second difference|
  over the 3 frames at each replan boundary, m/s) vs the same statistic inside chunks, robot self-contact share,
  free-space arm raise.
- Paired bootstrap: same scenes, seeds and tracker seeds; scenes resampled (2000 draws), 95 % percentile CI.

Kinematic (planner only, `scripts/cos_planner_eval.py --natural`): the chosen chunk of K = 4, Catmull-Rom upsampled to
50 Hz from the start pose; planned skate (sole-centre, stance-levelled), self-penetration (calibrated excess > 1.5 cm for
>= 3 frames), free-space arm raise (a hand above 0.72 m while > 0.35 m from every box for >= 0.3 s), arm jerk, upright
open-loop collision-free on high_step (pelvis >= 0.55 m, roll and pitch < 0.64 rad, exact clearance >= 0).

## S0 audit, S1 inference fixes (no training)

S1 flags (all off = W10; `tools/e5_closed_loop.py`): `--stitch c1ref|c1robot` (start tangent from the old reference /
measured robot velocity, keyframe-0 offset blended out over `--stitch_blend` s), `--rtc_late_cap` (cap of the RTC weight
for t >= 0.5), `--rtc_drop_colliding THR` (no RTC pin to an old remainder whose first frames clear by < THR),
best-of-K terms `--w_self --w_goal --w_skate --w_oog --w_arm`, `--min_lookahead`, `--side_deg` / `--no_offsets`, `--cfg`.
Tuning only on val-R (`scripts/nat_val_set.py`: val takes, test-200 selection rules, <= 20 per family); test-200 once
with the frozen config.

Gate S1 (Neon): replan pelvis velocity jump -70 %, self-contact -50 %, C4-clean not lower (paired CI lower bound of the
difference > -2 pp... reported as is).

## S2 COS v3 data (`scripts/cos_v3.py`)

Rules fixed before the build: PHUMA subsets whitelisted (humanml, EgoBody, GRAB, idea400, custom; idea400 only for
families without an arms part), multilingual name filter, C0 levelling before event mining (new high_step / crawl events
not covered by v2 synthesised with the unchanged COS rules and C0-cleaned), verified_pen enforced, gates: self-penetration
> 1.5 cm beyond the neutral-walk calibration for >= 3 frames, planted skate > 0.12 m/s, unexplained arm raise; clean
open-space walks (family `open`); take-level split (sha1 % 100: < 10 test, < 15 val).

Gate S2 (Neon): 100 % verified_pen, 0 % game_motion, < 1 % self-penetration > 1.5 cm, median skate < 0.08 m/s, >= 20
unique test windows per family including high_step and crawl.

## Log

### 2026-12-02 S2 build (local CPU, `~/nat_data/natural/v3` = cluster `/l/.../cos/natural/v3` layout)

- mine: 83,053 clips levelled + re-mined in 83 s; 585 new event windows (high_step 393, crawl 209 event hits) not
  covered by a kept v2 scene. synth: 1,306 scenes; C0 clean kept 114 (high_step 104, crawl 10): 630 crawl scenes go as
  `acrobatic` and they are broken motions (pelvis up-axis -1, hands 47 cm below the floor), so the removal is right.
- Gate measurement fix before the audit: retargeted feet are often pitched, the flat-sole bottom of a planted foot sat
  2-5 cm above the levelled floor and the contact weight 2 - 2^(h/3 cm) vanished (skate read 0.0 on most KIT walks).
  Heights are now relative to the clip's stance level (commit 212240b). With it LAFAN1 walking reads 0.05-0.21 m/s
  (median 0.10); a corner / pivot-aware variant reads higher (0.18-0.23), so the retargets do slide.
- Audit of the 28,416 verified v2 + new scenes (artifacts `natural-motion/s2/`): planted skate median 0.245 m/s (p25 0.156,
  p75 0.363); self-penetration > 1.5 cm beyond the walk calibration in 42 % of scenes; provenance-only rules (PHUMA
  whitelist, names, verified_pen, event persistence) keep 14,197.
- Strict Neon gates: 1,847 scenes kept (6.5 %): arms_raised 41, crawl 27, high_step 108, open 118; arms share 48.5 %;
  kept skate median 0.079 m/s (passes < 0.08); verified_pen 100 %, game_motion 0 (pass); self-penetration > 1.5 cm 3.0 %
  (fails < 1 %: the build share ignores the >= 3-frame rule); unique test windows per family: crawl 1, high_step 2, duck 5,
  arms_raised 1, multi 1, detour 1 (fails >= 20).
- Structural: even with no naturalness gate at all the take-hash test split holds only crawl 2 / high_step 3 / duck 13
  unique windows, so ">= 20 test windows per family" cannot be met by thresholds. GATE S2 FAILED; line stopped,
  reported to the parent with the threshold sweep (`s2/gate_threshold_sweep.csv`) for a decision.

### DEVIATION (PI decision 2026-12-02, option B): S2 gate failed; S3 proceeds on a tail-trimmed motion pool

Gate S2 failed with the strict thresholds (numbers above: 1,847 / 28,416 scenes kept, test windows crawl 1, high_step 2;
self-penetration > 1.5 cm 3.0 %). Why: the retargeted human data itself slides (planted skate median 0.245 m/s over all
verified scenes, LAFAN1 walking 0.10 m/s with the same measure), and the measurement bug that read 0 skate on pitched
retargeted feet is fixed (212240b), so the strict gate removes 94 % of the data rather than a bad tail. Decision (PI):

- Option B thresholds (`scripts/cos_v3.py --gate skate=0.30,selfpen_excess=0.03,arm_frames=50`): drop a scene when its
  planted skate > 0.30 m/s, or it self-penetrates > 3 cm beyond the neutral-walk calibration for >= 3 frames, or a hand is
  raised (> 0.72 m) while > 0.35 m from every box for >= 1 s. Provenance rules unchanged (PHUMA whitelist incl. 0 %
  game_motion, multilingual names, verified_pen 100 %, event persistence after levelling).
- Arms families capped at <= 35 % of planner examples at shard build; the 118 strict open walks kept plus any clean
  walking B admits, up to ~10 % of examples.
- Identical motion pool for every planner arm: cosC, wsC and nocfC are built from the same B-kept windows (wsC / nocfC
  counterparts by scripts/e1_synth.py on exactly those windows; open walks shared by all arms) and trained with the
  same losses and schedule.
- Rare families: the ">= 20 unique test windows per family" gate is replaced by kinematic gates for crawl / high_step on
  val + test takes pooled, plus the closed-loop per-family rows; every crawl / high_step / duck number is printed with
  its unique takes / windows; rows with <= 3 unique takes are called anecdotal, never a per-family success rate.
- S3 kinematic gate UNCHANGED: planned skate < 0.08 m/s (median), self-penetration < 1 %, free-space arm raise < 5 %,
  upright high_step open-loop free >= 60 %, and cosC beats wsC; the data reference row (same metrics on the data chunks of
  the same situations) is reported next to every planner row, to show whether the losses push plans below the data.
- Fallback if planned skate misses (NOT started; PI to be told first): clean the motions by contact-based foot locking
  (optimise joint angles through the differentiable FK so planted feet have zero velocity while staying near the
  original pose) instead of discarding data.

### S1 protocol fixed before the first val-R run (BlinkMimic nat-motion 9fe6bfc, `e5nat/s1.py`, `e5nat/s1.sbatch`)

One GPU job: (1) val-R (val takes only), cosC_s0 x unified_s0, seed 7, both speeds, ON flags, configs: base (W10),
c1ref, c1robot, rtc (c1ref + RTC late cap 1.0 + drop colliding < 2 cm), score (rtc + w_self 1, w_goal 0.02, w_skate
0.05, w_oog 1, w_arm 0.02), robotscore (score with c1robot), and score + one add-on each (side 45 deg, no offsets,
min look-ahead 0.8 m, cfg 1.5, cfg 1.0); (2) a combo of every add-on that helped alone (if >= 2); (3) selection:
J = mean reference replan pelvis velocity jump, SC = mean robot self-penetration time (calibrated rule), C = C4-clean,
pooled over both speeds; eligible if C >= C_base - 0.02 and SC <= 1.05 SC_base; pick the lowest J, ties within 5 % ->
higher C; none eligible -> base; (4) test-200 once (canonical file
`/l/users/konstantin.smirnov/cos/splits_v2/test200.jsonl`, sha256 84c1472798d79e4993766f1f031dfb1b1e934a2a38d3e186500c8df68191c00d,
200 rows, each naming a folder with `scenes.jsonl` + `motions/<window>.npz`; NOT the C4-corridor rebuild `sets/t200.jsonl`;
the same file for every test-200 run of S1, S3 and S4): base vs the selected config, cosC_s{0,1} x unified_s{0,1,2} x
{0.15, 0.30} m/s, seed 7, pairs by (planner, tracker, speed, scene); (5) paired bootstrap over scenes (2000 draws).
Gate S1: relative change of J <= -70 %, of SC <= -50 %, C4-clean difference with CI upper bound >= 0 and mean >= -1 pp.
Predictions: c1ref/c1robot cut J by 50-80 % (the 0.38 m/s replan jump is mostly the one-sided start tangent and the
keyframe-0 offset); best-of-K self term cuts SC by 20-50 %; C changes by less than 2 pp. Falsifier: J reduction < 30 %
with the stitching flags means the jump is not a stitching artefact.

## S3 pre-registration (committed before the first S3 training job)

Data (option B pool, local build `~/nat_data/natural/v3B` -> cluster `/l/.../cos/natural/s3/data/{cos,nocf,ws}`): 7,985
scenes (304 open walks: the 118 strict + 186 more that B admits, none overlapping a strict window); planner shards with
`--no-tracked --hist --per-traj 12 --fam-per-traj high_step=24,crawl=24,open=16 --fam-every high_step=2,crawl=2
--pre-event high_step --fam-keep arms_*=0.33`: train 42,850 / val 1,735 / test 3,779 examples per arm, identical scene
names and chunk starts in all three arms (nocf / ws via `--ref-index`); train shares: arms 28.9 %, open 9.0 %,
history known 85 %.

Recipe (identical for cosC, wsC, nocfC; seeds 0 and 1; `hpc/nat_s3_train.sbatch`): E1 mix (the 12 planner-v1 train
shards + the arm's train shards), COS share 0.5 of every batch (the E1 mix ratio), from scratch (fresh normalizer, no
warm start), 40k steps, lr 3e-4, warmup 1000, batch 512, EMA 0.999, chord goals on COS, history prefix 3 frames (0.3,
0.2, 0.1 s; dropout 0.3; unknown on v1 rollouts), auxiliary losses on the denoised estimate weighted by t^2 with weights
vel0 0.5, deriv 0.2, skate 0.02, self 0.2, clear 0.05, ramped linearly from 0 over the first 5k steps (at init the clearance hinge on random plans is ~5x the flow loss) (calibrated on data: data-level terms 0 / 0 / 13.5 / 0.034 / 0,
a pure 0.3 m/s glide reads skate 12.6, standing 0). 10 Hz keyframes + Catmull-Rom (25 Hz only if the skate / hurdle gate
fails).

Evaluation (`scripts/cos_planner_eval.py --natural --goal-mode chord`): COS test takes for all families, val + test takes
pooled for crawl / high_step (unique windows and takes printed; <= 3 takes = anecdotal); K = 4, best-of-K; rows: the six
S3 planners, the frozen cosC_s0 / s1 (no history), and the data chunks of the same situations.

Gate S3 (unchanged): planned skate median < 0.08 m/s, self-penetration < 1 %, free-space arm raise < 5 %, upright
high_step open-loop free >= 60 %, and cosC beats wsC (exact collision of the chosen chunk on COS boxes, paired CI of
cosC - wsC below 0, both seeds).

Predictions: data row planned skate median 0.12-0.18 m/s; S3 cosC 0.06-0.10 m/s (about even odds of < 0.08);
self-penetration 0.3-1.5 %; free-space arm raise 1-4 %; upright high_step free 55-80 %; cosC - wsC exact collision
-2 to -6 pp (60 % chance the CI excludes 0); S3 cosC within 3 pp of the frozen cosC on exact collision.
Falsifiers: planned skate of S3 cosC >= the data row -> the skate loss does not push plans below the data (then the
foot-locking fallback, after telling the PI); cosC not better than wsC -> the COS-construction advantage does not
survive the cleaned pool; S3 cosC worse than frozen cosC by > 5 pp exact collision -> the natural-motion recipe costs
avoidance and S4 / the loop must show it is worth it.

## S4 pre-registration (committed before the first S4 training job)

Tracker code: BlinkMimic local branch nat-motion (never pushed), job script `e5nat/s4.sbatch`. CAT side:
`scripts/nat_bm_export.py` (motions) and `scripts/nat_selfcol_pairs.py` (contact pairs).

Data (`motions_v3B`, cluster `/l/.../cos/natural/s4/motions_v3B`): one file per unique window with >= 1 kept scene of the
S2-B pool, split by take_split_v3. Train has 1,291 windows (1.61 h). Val has 70 and test has 144. Train also gets these
augmented copies:
- `__kf` (208 windows, 0.25 h): a 30 % draw of windows, sampled at 10 Hz and Catmull-Rom upsampled in the planner's 35-d
  pose space. This is exactly the closed loop's reconstruction of a chunk; joint error median 0.08 rad, p90 0.20 rad.
- `__kk` (206 windows, 0.26 h): half of that draw also gets 1 s replan kinks. Each kink sets a new offset of
  +-3 cm x/y and +-5 deg yaw (redrawn each time, not accumulated), blended in over 0.10-0.25 s. The largest
  frame-to-frame pelvis velocity jump has median 0.19 m/s and p90 0.31 m/s.
- `__sl` (142 windows, 0.29 h): open walks slowed to a mean pelvis speed of U[0.25, 0.5] m/s; the slow-down factor is
  at most 2.5.

Total train is 2.41 h. The frozen unified trackers used 3,045 windows (3.34 h) of motions_v1. No test-200 take and no
val-R take is in train (asserted by the exporter and checked: 0 of 200, 0 of 83).

Recipe: the frozen unified recipe (PRESET[main], 7000 iterations, ckpt every 500, the same BM_* environment), plus:
- Self-collision as hard contacts: 382 explicit MuJoCo pairs, margin 0, between non-adjacent proxy primitives. These are
  the evaluation rule's pairs whose calibrated tolerance is the bare 1 cm, i.e. they never overlap in LAFAN1 neutral
  walking. The 97 pairs the conservative proxy overlaps in normal walking (elbow-torso, hand-hip, ...) stay contact-free.
  A per-pair tolerance is not possible: MuJoCo ignores a gap above the margin, and mujoco_warp rejects non-zero pair
  margins with MULTICCD.
- Actuation-latency DR: per step and world, the previous target holds for k ~ U{0..4} physics substeps, i.e. 0-20 ms.
  Deviation from the planned 20-40 ms: the recipe's observation pipeline is stateless (needed for the CUDA-graph
  masked reset), and the world model sees only (a, a_prev). A longer latency would be an unmodelled mismatch between
  imagination and the simulator.
- Smoothness setting, swept:
  - a: action rate -0.1 (default);
  - b: action rate -0.3, extra arm action rate -0.3, joint acceleration -2.5e-6 per (rad/s^2)^2;
  - c: action rate -0.5, extra arm action rate -1.0, joint acceleration -1e-5.
  All terms are multiplied by dt like the rest of the reward, and the reward is shared by the simulator and the world
  model's imagination.

Checked, not changed:
- The environment has no action low-pass filter: target = default + joint offset DR + alpha * a.
- The PD is MuJoCo's implicit position actuator: 10 Hz natural frequency and damping ratio 2 on the reflected armature.
  Gains are kept for sim-to-real consistency with the frozen trackers.

Evaluation physics is unchanged (no self-collision pairs, no latency), so the S4 trackers are scored in the same
simulator as the frozen ones.

Sweep and selection (validation only):
- Settings a, b and c, seed 0. Oracle runs (human reference, `--mode oracle`) on val-R (83 scenes), plus the frozen
  unified_s0 under the same harness.
- Eligible if oracle C4-clean >= frozen - 2 pp and fall share <= frozen + 2 pp.
- Choose the lowest arm-jerk ratio: robot mean |d3q/dt3| over the 14 arm joints divided by the reference's, pooled over
  scenes. Ties within 5 % go to the higher C4-clean. If none is eligible, use a.
- Then seeds 1 and 2 of the chosen setting.

Gate S4 (oracle, test-200, 3 seeds pooled; frozen unified_s0-2 reported alongside): arm-jerk ratio <= 1.3 and oracle
C4-clean >= 90 %.

Then the full loop on test-200:
- S3 cosC_s{0,1} x S4 seeds {0,1,2} x {0.15, 0.30} m/s with the S1-selected inference config, against the frozen
  baseline (cosC x unified, W10 base config) and against S3 planners with the frozen trackers. The last comparison
  separates planner and tracker effects.
- Metrics: C4-clean and C4-clean + self-collision, contact, hurdle, per family (windows/takes printed; <= 3 takes =
  anecdotal), and every naturalness metric.
- Paired bootstrap over scenes.

Predictions:
- Frozen oracle arm-jerk ratio 1.5-3; S4 a 1.3-2.0; b or c 1.0-1.4, with b or c selected.
- Oracle C4-clean of the selected setting within +-3 pp of frozen. Less data (2.4 h vs 3.3 h) may cost 1-4 pp on rare
  families.
- About even odds of passing the gate.

Falsifiers:
- a, b and c equal in arm jerk (within 10 %): the reward weights do not drive the jitter. It then comes from the
  observation noise or the policy, not from a missing smoothness cost.
- The selected setting loses > 5 pp oracle C4-clean: smoothness costs tracking, and the full loop must show it pays off.

### 2026-12-02 ~20:45 Gate S1 (val-R selection): FAILED by the pre-registered rule

Job 347975 ran the full val-R sweep (83 scenes, val takes; cosC_s0 x unified_s0, seed 7, both speeds, 166 episodes per
config). No config was eligible: every config lost more than 2 pp of C4-clean against base (0.849). By the rule the
pick is base, so S1 fails its gate. The test-200 stage would have compared base with base, so I cancelled my own job
after 3 base runs. The W10 test-200 before row comes from the eval delegate's t1_w10t200 list.

Paired val-R differences vs base (scene bootstrap, 95 % CI):
- **score_side45** (closest miss):
  - replan jump J -76 % (0.317 -> 0.076 m/s);
  - robot self-penetration time -54 % [CI of the difference -0.85, -0.30 s];
  - C4-clean -2.4 pp [-8.4, +3.6];
  - arm jerk -14 %; skate -10 %.
- **score**: J -77 %, self-penetration -64 %, C4-clean -6.6 pp [-14.5, +1.2].
- **rtc**: J -77 %, self-penetration +21 %, C4-clean -2.4 pp [-9.6, +4.8].
- **c1ref**: J -70 %, C4-clean -3.6 pp [-9.0, +1.8].
- **cfg 1.0 / 1.5**: C4-clean -13 pp, contact roughly doubled.

Finding: the stitching fixes remove the reference's replan jump (-70 to -78 %), but the robot's own pelvis velocity jump
at replans was already small (0.061 m/s) and drops at most 15 %. The tracker already filtered the reference jump, so
it is not what makes the executed motion look unnatural. Arm jerk (robot, ~208 rad/s^3) falls 14-20 % with the
best-of-K naturalness terms.

Artifacts: natural-motion/s1/ (s1_select.json, s1_valR_paired.{json,csv}, job log).

### 2026-12-02 PI decision after gate S1

Accepted: S1 failed; the full loop stays on W10 base inference. Cancelling the base-vs-base test stage was right.

Also run, labelled everywhere **post-hoc exploratory, not selected by the pre-registered rule**: score_side45 on
test-200 to measure the naturalness / success trade-off.
- List `lists/s1x_posthoc.txt`: cosC_s{0,1} x unified_s{0,1,2} x {0.30, 0.15}, seed 7, `--episode_s 20` and the W10
  flags, i.e. the eval delegate's t1_w10t200 cells.
- The W10 base cells are re-run in the same harness and job, so the pairing is like for like. The t1_w10t200 rows are
  the cross-check.
- Report: paired scene-bootstrap CIs for C4-clean, self-penetration time, arm jerk, skate and contact.
- Queued in the next alternation slot after the retrain jobs.

### 2026-12-02 23:52 S3 seed-0 trainings done (job 347984)

cosC_s0 and wsC_s0 completed all 40k steps in 176.5 min each (3.8 steps/s, two runs sharing one RTX 5000 Ada; job RSS at
the 40 GB cap but not killed). Checkpoints are in `/l/.../cos/natural/s3/train/{cosC_s0,wsC_s0}/planner.pt`.

Internal held-out monitor at 40k steps (not the gate metric; v1 test + arm val takes, K = 1):

| run | scene collision-free | goal error |
|---|---|---|
| cosC_s0 | 0.918 | 0.047 m |
| wsC_s0 | 0.928 | 0.043 m |

Gate S3 metrics come from `hpc/nat_s3_eval.sbatch`, which runs at the start of job 348315.

### 2026-12-03 S3 seed-0 kinematic evaluation (job 350389, CAT f070aa1)

The first attempt (job 348315) failed: the data's scene index pins dep-1 paths
(`~/nat_data/natural/v3B/scenes_v3/<source>/scenes.jsonl`).
- Fix: one tar of the 7 scene files (`/l/.../natural/v3B/scenes_v3_jsonl.tar`), unpacked into the job's node-local
  `$TMPDIR` and mapped through `CAT_PATH_MAP`.
- `cos_planner_eval.py` now imports `cat_mjlab` so the map is installed before any scene file is read.

Setup:
- `--goal-mode chord --natural --cos-splits cos_test,test --samples 4`.
- 5,514 situations, 192 windows, 156 takes, 0 dropped.
- Deviation from the text above: val + test takes are pooled for every family, as the committed sbatch does, not only
  for crawl / high_step.
- Seed 0 only (seed-1 trainings are queued).
- The frozen planners have no history prefix.
- Paired CIs: bootstrap over the same situations (cos_planner_eval).

| row | skate median (m/s) | self-pen. | arm raise (free space) | arm jerk median | upright high_step free | exact collision (chosen) | any-of-4 free | goal err (m) | diversity (m) |
|---|---|---|---|---|---|---|---|---|---|
| data chunks | 0.175 | 3.75 % | 16.4 % | 68.1 | 1.00 | - | - | - | - |
| frozen cosC_s0 | 0.359 | 16.0 % | 15.2 % | 96.6 | 0.569 | 13.9 % | 89.5 % | 0.195 | 0.142 |
| frozen cosC_s1 | 0.360 | 16.2 % | 16.4 % | 97.7 | 0.564 | 14.7 % | 88.7 % | 0.193 | 0.142 |
| S3 cosC_s0 | 0.252 | 3.6 % | 7.9 % | 91.2 | 0.569 | 15.7 % | 86.3 % | 0.216 | 0.077 |
| S3 wsC_s0 | 0.244 | 4.3 % | 8.0 % | 93.8 | 0.553 | 17.1 % | 84.8 % | 0.201 | 0.064 |

Paired differences, S3 cosC_s0 minus frozen cosC_s0 (95 % CI):

| metric | difference |
|---|---|
| skate | −0.117 m/s [−0.124, −0.110] |
| self-penetration | −12.4 pp [−14.0, −10.9] |
| arm raise | −7.4 pp [−8.9, −6.0] |
| arm jerk | −3.9 [−6.9, −0.9] |
| exact collision (chosen) | +1.7 pp [−0.3, +3.8] |
| any-of-4 free | −3.2 pp [−5.3, −1.1] |
| hand collision | +2.5 pp [+1.5, +3.6] |
| goal error | +2.1 cm [+1.4, +2.9] |

Against frozen cosC_s1 the signs and magnitudes are the same.

cosC_s0 minus wsC_s0:

| metric | difference |
|---|---|
| exact collision | −1.4 pp [−2.6, −0.3] (cosC better) |
| any-of-4 free | +1.6 pp [+0.4, +2.7] |
| goal error | +1.5 cm (wsC better) |
| skate | +0.011 m/s (wsC better) |

Families:
- crawl: 1 take, 144 windows, so ANECDOTAL. S3 cosC 6.9 % vs frozen 56 % collision.
- high_step: 5 takes, 543 windows. Upright free is 0.569 for both frozen and S3.
- detour: S3 is worse by +13 pp collision [+8.8, +17.4].
- arms_tucked: S3 is better by −6.4 pp.

Gate S3 (as written): **FAILED on 4 of 5 criteria for seed 0.**

| criterion | result | gate |
|---|---|---|
| skate | 0.252 m/s | < 0.08 m/s |
| self-penetration | 3.6 % | < 1 % |
| arm raise | 7.9 % | < 5 % |
| upright high_step free | 0.569 | ≥ 0.60 |
| cosC beats wsC | met for seed 0 (CI excludes 0) | both seeds needed; seed 1 pending |

Predictions:
- Right: data skate 0.12–0.18 (0.175); S3 within 3 pp of frozen on exact collision (+1.7).
- Wrong: S3 skate 0.06–0.10 (0.252); self-penetration 0.3–1.5 % (3.6 %); arm raise 1–4 % (7.9 %).

Falsifier triggered: S3 cosC skate (0.252) is ≥ the data row (0.175).
- The skate loss does not push the plans below the data.
- Per the pre-registration, the foot-locking fallback is NOT started; the PI is told first.

Reading (inference):
- S3 removes most of the frozen planner's excess self-penetration (16 % → 3.6 %, at the data's 3.75 %).
- It removes about a third of its skate.
- It halves the free-space arm raise, below the data's 16 %.
- The cost: K-sample diversity halves, any-of-4 free drops by 3 pp, and detour collisions rise.
- The < 1 % self-penetration and < 0.08 m/s skate thresholds sit below the data's own values (3.75 %, 0.175 m/s) on this
  metric. A planner that imitates the data cannot meet them without cleaner data (foot locking) or stronger losses.

Job notes:
- The S4 trainings in the same job died at start with CUDA OOM. The allocated GPU (gpu-03, CUDA_VISIBLE_DEVICES=6) held
  29.6 GB from another user's long-running process outside our jobs.
- The e5nat scripts now stop at once when the allocated GPU has < 20 GB free (BM nat-motion 7c48556). S4 is resubmitted
  in the next slot.

### PI decision 2026-12-03 on S3 seed 0: option (b)

- The verdict stands as pre-registered: S3 seed 0 FAILED 4 of 5 criteria and the skate falsifier fired. The thresholds
  are not changed.
- Secondary comparison against the data row, POST HOC: the skate and self-penetration thresholds (< 0.08 m/s, < 1 %) are
  below the data's own values (0.175 m/s, 3.75 %).
- S3 seed 1 runs as planned ("nocf:0 cos:1", then "ws:1 nocf:1").
- Foot-locking code may be written and unit-tested in parallel. No foot-locking cleaning or retraining runs without the
  user's OK after seed 1.

### 2026-12-03 Foot-locking code (written and unit-tested only, NOT run on the data)

Code:
- `cat_mjlab/cos/footlock.py`. It uses the planted-foot weights of `cos_v3.motion_gates` (the S2 audit and S3 gate skate
  metric), held fixed from the input.
- It optimises per-frame joint offsets and pelvis position offsets with Adam through the differentiable FK.
- Objective: planted sole-centre horizontal velocity to 0; planted sole height kept; floor; stay near the input; smooth
  corrections.
- Joint limits are projected after each step.
- A window whose measured skate does not drop is returned unchanged.

`tests/test_footlock.py` (6 tests, all pass):
- metric arithmetic;
- a still pose stays unchanged;
- weights are stance-relative;
- a short clip is passed through;
- a gliding stance is locked (skate falls by more than half; orientation, joint limits and sole height kept);
- the never-worse rejection.

CLI `scripts/nat_footlock.py`: cleans a scenes_v3 tree into a new tree, keeps M_in, and writes per-window before/after
stats.

Settings check on 12 random windows (local CPU, summary only, no tree written; before the rejection rule):
- median skate 0.164 → 0.027 m/s;
- self-penetration not worse;
- median of the per-window mean joint change 0.005 rad.

Open item before any data run:
- peak changes are large (p90 of max joint change 0.54 rad, p90 of max pelvis shift 10.5 cm);
- 2 of the 12 windows got worse (now rejected by the rule).
- A cap on peak change or a weight sweep is needed.

Nothing runs on the data without the user's OK after S3 seed 1.
