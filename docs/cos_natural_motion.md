# COS natural motion (S0-S4): pre-registration and log

Goal: the G1 whole-body obstacle-avoidance system (COS flow planner + BlinkMimic tracker, closed loop) moves naturally
without losing collision-free success. Plan: Gemini Neon's fix review (`eval-plan/gemini_neon_fix_review.md`) plus our own
fixes; the PI authorised training for S3 and S4 only. Everything below is written BEFORE the runs it describes; numbers
measured later are appended under "Log" with paths, never edited into the predictions.

Frozen baseline "W10 cosC loop" (never overwritten): planner cosC (E1, `rss_exp/e1/train_lf/cosC_s{0,1}`), 2 s chunks of 20
keyframes at 10 Hz, K = 4 samples (2 at +-90 deg), score `min_clear.clamp(max=0.10) - 0.02*|sin(offset)|`, replan every
1.0 s, soft RTC, cfg 2.0, Catmull-Rom to 50 Hz; tracker BlinkMimic unified (`rss_exp/e5/tracker/unified_s{0,1,2}`).
Test-200: 80.8 % C4-clean (re-run 84.5 % at 0.30 m/s, 79.5 % at 0.15 m/s).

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
