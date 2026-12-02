# COS system videos: the full closed loop on the 200 held-out COS scenes (test-200)

Date: 2026-12-02. Request: "visualize these 200 unseen scenes (create a video of planning and traversal)". Later changed
to a single video covering all scenes at 0.30 m/s, instead of one clip per scene. Evaluation and rendering only; no
training.

## Configuration (W10, cosC)
Planner `cosC_s0`: flow matching, trained on COS with leak-free chord goals. Tracker `unified_s0`: BlinkMimic on the
unified 34.4 kg G1 with the 35-primitive proxy. Sampling seed 7. Loop: `--mode planner --rtc 1 --dt 1.0 --guide
geodesic --geo_inflate 0.25 --score_batch 8000`, speeds 0.30 and 0.15, 20 s episodes. Tracker env flags as in its
`bm_env.txt`: `BM_UNIFIED=1 BM_ROOT_POS_STD=0.1 BM_MOTION_GLOB=*.npz BM_ANCHOR_OBS=1`. `BM_UNIFIED_XML` and
`--train_xml` point to a cluster copy of the colleague's `g1_training_server.xml`; only the mesh paths were changed (to
the cluster CAT worktree `cos_9c1edb0`). `BM_UNIFIED_PROXY` points to a copy of `proposal.json`.

## Code
- BlinkMimic side: a cluster worktree of the BlinkMimic clone, branch `e5-videos` (local only; origin is the author's
  repository). Base `c5e1c8e`, plus the E5 patch `rss-e5.patch`, applied without `tools/cos_obstacle_eval.py`: that
  E11 hunk does not apply on this base, and the loop doesn't use the file. Plus the changes below. The full change set
  is in `scripts/e5v/blinkmimic-e5-videos.patch` (`git am` on `c5e1c8e`). `data/` is a symlink to the clone's robot
  description.
- `--cat_root`: CAT worktree at `9c1edb0`. Its `cat_mjlab/` is identical to `d02d7fe`, the read-only CAT modules E5
  used (empty `git diff 9c1edb0 d02d7fe -- cat_mjlab/`). The cluster's main CAT clone has no `cat_mjlab/planner`.
- `scripts/e5v/e5_closed_loop.py`: new opt-in flag `--save_plans`, which writes `plans.npz`:
  - per replan, all K sampled chunks as world-frame qpos keyframes (`kq [R, C, K, 20, 36]`), the written reference
    keyframes (`key`), the chosen index, per-sample clearance and score, the look-ahead point, and the robot pose;
  - per scene, the guide polyline (steepest descent on the geodesic grid; the chord for `--guide chord`), plus goal
    and start;
  - per step, the index of the box in contact (`contact_box [T, C]`).

  With the flag off, no new code runs (no extra RNG draws or tensor ops), and `summary.json` drops the `save_plans`
  key so its schema doesn't change. A smoke test (4 scenes × 4 s) could not show byte identity: the harness is not
  bit-reproducible on GPU. Two flag-off runs differ by up to 6.5 cm in qpos after 4 s, about as much as flag-on vs
  flag-off (chosen sample identical in all but one replan). `e5_merge.py` also merges `plans.npz` (PARTS > 1).
- `scripts/e5v/e5v_render.py`: one clip per scene from a `--save_plans` run (MuJoCo EGL, our 34.4 kg G1 meshes).
  `--tile` gives 960x510 clips for the montage, with thicker lines, a stronger ghost, and only time / contact / outcome
  as text. Without `--tile`: 1280x720 with a full text overlay. It also writes `index.csv`.
- `scripts/e5v/e5v_montage.py`: a title card with the run's numbers, then 4x4 pages per family (title bar with family,
  page and legend; per-tile strip with scene id and outcome chip), all concatenated into one 1920x1080 H.264 MP4. It
  uses imageio-ffmpeg's static ffmpeg with `-threads 1` per input. Without that cap, the 16-input graph crashed on
  cluster nodes (SIGSEGV with the system ffmpeg, SIGABRT with 7.0.2), most likely because every decoder starts one
  thread per node core. The final video was built on a workstation CPU from the cluster clips.
- `hpc/e5v/`: `e5v_env.sh` (environment), `e5v_run.sh NAME PLANNER TRACKER SPEED SEED SCENES [extra]` (one run +
  `e5_score.py`; `PARTS` and `LOOP` can be overridden), `e5v_loop.sbatch` (`RUNS="name|planner|tracker|speed|seed|scenes|extra;..."`),
  `e5v_render.sbatch` (clips and/or montage), `e5v_smoke.sh/.sbatch`.

### Reuse on other scene sets (CAT benchmark scenes, a balanced COS set)
Same scene-list format (`scene`, `family`, `folder` with `scenes.jsonl` + `motions/<window>.npz`):

    RUNS="NAME|$PLANNER|$TRACKER|0.30|7|/path/scenes.jsonl|--save_plans" sbatch --export=ALL hpc/e5v_loop.sbatch
    RUN=.../out/NAME SPEED=0.30 OUT=.../clips/NAME TILE=1 SCENES=/path/scenes.jsonl sbatch --export=ALL hpc/e5v_render.sbatch
    python scripts/e5v/e5v_montage.py --clips .../clips/NAME --table .../out/NAME/table.json --out all.mp4 --speed 0.30

A 200-scene run takes about 2 min on one RTX 5000 Ada (rollout 46 s). Tile clips take about 2 min with 6 workers. The
montage takes about 4 min on CPU.

## Results (re-run on the cluster, 2026-12-02)
Outputs: `/l/users/<user>/cos/e5_videos/out/t200_cosC_s0_t0_v{0.30,0.15}_s7/` (`table.json`, `per_scene_scored.json`,
`plans.npz`, `rollouts.npz`). Wilson 95 % CIs. Contact = sim contact before the goal; fall/failure = tracker failure
(includes physical falls).

### 0.30 m/s (n = 200)

| Family | n | C4-clean % | goal % | contact % | hand contact % | fall/failure % | timeout % |
|---|---|---|---|---|---|---|---|
| **all** | 200 | 84.5 [78.8, 88.9] | 95.5 [91.7, 97.6] | 14.5 [10.3, 20.0] | 10.5 [7.0, 15.5] | 4.5 [2.4, 8.3] | 0.0 [0.0, 1.9] |
| arms_in | 38 | 86.8 [72.7, 94.2] | 97.4 [86.5, 99.5] | 13.2 [5.8, 27.3] | 10.5 [4.2, 24.1] | 2.6 [0.5, 13.5] | 0.0 [0.0, 9.2] |
| arms_raised | 39 | 82.1 [67.3, 91.0] | 94.9 [83.1, 98.6] | 15.4 [7.2, 29.7] | 10.3 [4.1, 23.6] | 5.1 [1.4, 16.9] | 0.0 [0.0, 9.0] |
| arms_tucked | 39 | 84.6 [70.3, 92.8] | 100.0 [91.0, 100.0] | 15.4 [7.2, 29.7] | 12.8 [5.6, 26.7] | 0.0 [0.0, 9.0] | 0.0 [0.0, 9.0] |
| detour | 11 | 72.7 [43.4, 90.3] | 90.9 [62.3, 98.4] | 18.2 [5.1, 47.7] | 18.2 [5.1, 47.7] | 9.1 [1.6, 37.7] | 0.0 [0.0, 25.9] |
| duck | 22 | 90.9 [72.2, 97.5] | 100.0 [85.1, 100.0] | 9.1 [2.5, 27.8] | 4.5 [0.8, 21.8] | 0.0 [0.0, 14.9] | 0.0 [0.0, 14.9] |
| high_step | 5 | 0.0 [0.0, 43.4] | 40.0 [11.8, 76.9] | 100.0 [56.6, 100.0] | 40.0 [11.8, 76.9] | 60.0 [23.1, 88.2] | 0.0 [0.0, 43.4] |
| multi | 24 | 87.5 [69.0, 95.7] | 91.7 [74.2, 97.7] | 12.5 [4.3, 31.0] | 12.5 [4.3, 31.0] | 8.3 [2.3, 25.8] | 0.0 [0.0, 13.8] |
| sideways | 22 | 100.0 [85.1, 100.0] | 100.0 [85.1, 100.0] | 0.0 [0.0, 14.9] | 0.0 [0.0, 14.9] | 0.0 [0.0, 14.9] | 0.0 [0.0, 14.9] |

### 0.15 m/s (n = 200)

| Family | n | C4-clean % | goal % | contact % | hand contact % | fall/failure % | timeout % |
|---|---|---|---|---|---|---|---|
| **all** | 200 | 79.5 [73.4, 84.5] | 88.0 [82.8, 91.8] | 13.5 [9.4, 18.9] | 10.0 [6.6, 14.9] | 5.0 [2.7, 9.0] | 7.0 [4.2, 11.4] |
| arms_in | 38 | 78.9 [63.7, 88.9] | 92.1 [79.2, 97.3] | 15.8 [7.4, 30.4] | 13.2 [5.8, 27.3] | 0.0 [0.0, 9.2] | 7.9 [2.7, 20.8] |
| arms_raised | 39 | 87.2 [73.3, 94.4] | 97.4 [86.8, 99.5] | 10.3 [4.1, 23.6] | 7.7 [2.7, 20.3] | 0.0 [0.0, 9.0] | 2.6 [0.5, 13.2] |
| arms_tucked | 39 | 82.1 [67.3, 91.0] | 87.2 [73.3, 94.4] | 12.8 [5.6, 26.7] | 12.8 [5.6, 26.7] | 5.1 [1.4, 16.9] | 7.7 [2.7, 20.3] |
| detour | 11 | 63.6 [35.4, 84.8] | 63.6 [35.4, 84.8] | 0.0 [0.0, 25.9] | 0.0 [0.0, 25.9] | 0.0 [0.0, 25.9] | 36.4 [15.2, 64.6] |
| duck | 22 | 90.9 [72.2, 97.5] | 90.9 [72.2, 97.5] | 0.0 [0.0, 14.9] | 0.0 [0.0, 14.9] | 4.5 [0.8, 21.8] | 4.5 [0.8, 21.8] |
| high_step | 5 | 0.0 [0.0, 43.4] | 0.0 [0.0, 43.4] | 100.0 [56.6, 100.0] | 0.0 [0.0, 43.4] | 100.0 [56.6, 100.0] | 0.0 [0.0, 43.4] |
| multi | 24 | 70.8 [50.8, 85.1] | 87.5 [69.0, 95.7] | 20.8 [9.2, 40.5] | 20.8 [9.2, 40.5] | 4.2 [0.7, 20.2] | 8.3 [2.3, 25.8] |
| sideways | 22 | 86.4 [66.7, 95.3] | 95.5 [78.2, 99.2] | 9.1 [2.5, 27.8] | 9.1 [2.5, 27.8] | 4.5 [0.8, 21.8] | 0.0 [0.0, 14.9] |

### Comparison with W10
| | 0.30 m/s | 0.15 m/s | pooled |
|---|---|---|---|
| this re-run (cosC_s0, unified_s0, seed 7) | 84.5 | 79.5 | 82.0 (contact 14.0) |
| W10, same seeds (lab server) | 86.5 | 72.5 | 79.5 |
| W10, 24 runs (2 planner × 3 tracker × 2 sampling seeds) | 86.6 | 75.0 | **80.8** [79.7, 81.9] (contact 14.7) |

This matches within a few pp. The largest gap is +7 pp vs the same seeds at 0.15. That is under the 8 pp
"stop and diagnose" bar and inside W10's own 0.15 spread over seeds (69.0–80.5 %). Paired per scene against the
same-seed W10 run, scenes flip both ways: at 0.30, 153 clean in both, 16 only here, 20 only in W10; at 0.15, 126 /
33 / 19 (sign test p ≈ 0.07). A single closed-loop run is not per-scene reproducible: the GPU sim is nondeterministic,
and the venv differs from the server's.

## Video and failure modes
Delivered (project artifacts, `cos-system-videos/`): `cos_test200_v0.30_all.mp4` (3:53, 36 MB, title card + 17
pages), `index_test200_v0.30.csv` (outcome, timing, proxy min clearance, page / tile / start time per scene), and
`README.md` (legend, page start times). The per-scene tile clips stay on the cluster (`clips/v0.30/`, 61 MB). Frames
were checked from clean, contact and fall scenes. 0.30 m/s has no timeouts.

At 0.30 m/s: 169 clean, 29 contact, 2 falls without contact.
1. high_step 0/5: the low bar lies below the guide's blocking band (0.35–1.0 m), and all samples are predicted to
   collide (−5 to −7 cm). The robot walks into the bar; 3 of 5 then fall or the tracker fails.
2. Hand or forearm grazes in narrow gaps: 21 of 29 contacts are hand contacts. Chosen-chunk clearance is about 0 cm and
   the depth a few mm; 22 of 29 contact scenes still reach the goal.
3. Contact with supports or distractors next to the main obstacle (duck support posts, a pillar beside a doorway).
4. Runaway plans: in 6 of the 9 fall/failure scenes the chosen chunk starts 0.8–2.9 m from the robot and ends up to
   7.7 m away (15 of 1,195 replans, in 8 scenes). These chunks score exactly 0.297 m clearance, which looks like the
   edge value of the scorer's local grid, so the safety check does not catch them. The tracker then chases the jump
   and fails. Possible guard (not tried): reject chunks whose first keyframe is > 0.3 m from the robot or that leave
   the grid.
5. At 0.15 m/s (numbers only): timeouts, 7 % overall and 4 of 11 detour scenes.

## Follow-up: planner vs tracker diagnostic (same day)
Question from the user: does the motion look unnatural because the tracker never trains on what it follows between
plans?
- Oracle run (`--mode oracle`, unified_s0, same harness; `LOOP="--mode oracle --rtc 0 --dt 0.5"`): 93.0 % clean
  [88.6, 95.8] on test-200.
- `scripts/e5v/e5v_diag.py` (`hpc/e5v/e5v_diag.sbatch`) picks 16 scenes and renders 2 scenes × 3 tiles per page:
  human M, oracle, and the planner loop with its 50 Hz reference. The reference is rebuilt from `plans.npz['key']`
  with the loop's Catmull-Rom basis and fits the recorded reference root to 0.004 cm. The script also computes foot
  skating, joint jerk and the reference seams at replans.
- Medians over the 16 scenes, foot skating / joint jerk:

  | | foot skating (cm/s) | joint jerk (rad/s³) |
  |---|---|---|
  | human M | 23.0 | 205 |
  | oracle robot | 22.6 | 499 |
  | planner reference | 36.3 | 126 |
  | planner-loop robot | 28.9 | 449 |

- At replan seams, the pelvis velocity changes 11× more than inside a chunk and the joint velocity about 6× more.
  Position stays nearly continuous. The robot lags its reference by 6.5 cm at each replan.
- Reading: the jitter comes from the tracker in simulation, equally on human motion. The planner adds foot sliding and
  a velocity kink every second. Video and note: artifacts `cos-system-videos/diagnostic_human_oracle_planner.mp4`,
  `README.md`.
