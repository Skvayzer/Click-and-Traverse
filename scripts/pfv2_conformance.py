#!/usr/bin/env python3
"""Conformance table of PF v2 (spec item -> file:line -> check), with line numbers resolved from the code so that the
table cannot drift: python scripts/pfv2_conformance.py > docs/cos_pf_v2_conformance.md
Checks name scripts/pfv2_selfcheck.py entries (selfcheck:NAME, results in ~/nat_data/pfgen/v2/selfcheck.json),
scripts/pfv2_unit.py cases (unit:X) and scripts/pfv2_gait_audit.py (audit)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = Path.home() / "nat_data/pfgen/v2"
P = "cat_mjlab/pfv2/"

ITEMS = [
    # id, spec item, [(file, regex)], check, status
    ("A1", "C0-levelled windows; solver gets no family / events labels",
     [(P + "run.py", r"^def run_window"), ("scripts/pfv2_build.py", r"dz = motion.PHYS_FLOOR")],
     "run_window(ctx, M, wid, take) has no label argument; unit (a)-(d) windows carry none", "done"),
    ("A2", "gait_bank_v2.pkl with Fix-1 QC (closure <= 2 cm, ptp z <= 8 cm, stance var <= 3 cm, top_body in "
           "[1.22, 1.38] m); v1 untouched",
     [(P + "motion.py", r"^QC = "), (P + "motion.py", r"^def cycle_qc"), ("scripts/pfv2_build.py", r"^def cmd_bank")],
     "selfcheck:A.bank_v2_qc_all_pass; audit (step 0)", "done"),
    ("A3", "D at 4 phases {0, .25, .5, .75}", [(P + "motion.py", r"^PHASES = "), (P + "motion.py", r"for ph in PHASES")],
     "unit (a)-(d) records (k_star)", "done"),
    ("A4", "cycle by path speed v_path = (1/(T dt)) sum |dp|",
     [(P + "motion.py", r"^def path_speed"), (P + "motion.py", r"^def pick_cycle")], "code reading; bank stores speed_path",
     "done"),
    ("A5", "vertical alignment by median stance-foot sole height", [(P + "motion.py", r"^def align_z")],
     "unit renders (D* feet on the floor)", "done"),
    ("A6", "elastic default path p* (fixed endpoints, end tangents); D_geo follows p*",
     [(P + "motion.py", r"^def elastic_path"), (P + "motion.py", r"^def d_geo")], "selfcheck:A.elastic_path; unit (b)",
     "done"),
    ("B1", "Q(M): 4-phase D and blends alpha in {0.6, 0.8}", [(P + "cf.py", r"^def build"), (P + "cf.py", r"^def blend")],
     "unit records (Q names)", "done"),
    ("B2", "relax head/trunk + knee (upright)", [(P + "cf.py", r"^def upright")], "unit (a)", "done"),
    ("B3", "relax left / right arm to the multi-subject neutral arm",
     [(P + "cf.py", r"^def arm_neutral"), (P + "run.py", r"self.neutral_arm = ")], "unit (d)", "done"),
    ("B4", "relax swing foot", [(P + "cf.py", r"^def feet_ik")], "code reading", "done"),
    ("B5", "crab-angle yaw: tau in [-0.2, 0.6] s, interior [0.6 s, T-0.6 s], speed > 0.25, trunk+head+shoulders, "
           "alpha_crab in [35, 110] deg, no self-median, theta_path SG, theta_torso from torso_link xmat",
     [(P + "cf.py", r"^def crab"), (P + "cf.py", r"^def yaw_relax")], "code reading", "done"),
    ("B6", "relax pelvis lateral -> p*", [(P + "cf.py", r"^def lateral")], "unit (b)", "done"),
    ("C1", "null from >= 200 straight TRAIN walks (name filter + geometric check)",
     [("scripts/pfv2_build.py", r"^def _walk_windows"), (P + "motion.py", r"^NULL_EXCLUDE")],
     "null.json meta (n, windows); unit (c) held-out real walks", "done"),
    ("C2", "S_q = mean of top 0.3 s of max_{v in inside_t} d_M(v)",
     [(P + "sig.py", r"^def excursions"), (P + "sig.py", r"^def top_mean")], "code reading", "done"),
    ("C3", "empirical / GPD p-values; Holm-Bonferroni alpha = 0.05",
     [(P + "sig.py", r"^class Null"), (P + "sig.py", r"^def holm")], "selfcheck:C.holm_and_null", "done"),
    ("C4", "arm null: Mahalanobis of (z_hand - z_pelvis, y_hand torso) + core occupancy (>= 50 % of cycles)",
     [(P + "sig.py", r"^def arm_features"), (P + "sig.py", r"^def core_occupancy")], "unit (d)", "done"),
    ("D1", "exact box SDF; s = d_k(p_s) - r_s over the 35 primitives; TorchFK Jacobians",
     [(P + "geom.py", r"^def box_sdf_local"), (P + "geom.py", r"^def capsule_signed"), (P + "geom.py", r"^def box_box_sat"),
      (P + "kkt.py", r"    def jacobian")],
     "selfcheck:D.box_sdf_formula, D.capsule_vs_bruteforce, D.box_box_sat_equals_collision, E.jacobian_vs_fd", "done"),
    ("D2", "Phi = sum_k w_k sum_s alpha_s phi(s), phi = 1/3 max(0, rho - u)^3; binarize / sharpen w",
     [(P + "geom.py", r"^def phi"), (P + "stage2.py", r"^def phi_sum"), (P + "stage2.py", r"^def to_boxes")],
     "selfcheck:D.phi_cubic", "done"),
    ("E1", "J0 with tau_a = sqrt(R/Q) ~ 0.3-0.5 s (body space, allowed by the idea doc)",
     [(P + "kkt.py", r"^def j0")], "unit (e) uses J0 deltas", "done"),
    ("E2", "stance contacts J_c with closed-form lambda projection",
     [(P + "kkt.py", r"^def contact_jacobian"), (P + "kkt.py", r"^class KKT"), (P + "kktterm.py", r"^class KKTTerm")],
     "unit (e) KKT residual true vs perturbed", "done (wired last)"),
    ("E3", "KKT residual with SG-smoothed qdd", [(P + "kkt.py", r"^def sg_d2"), (P + "kktterm.py", r"    def residual")],
     "unit (e)", "done (wired last)"),
    ("F1", "F3: log(1 + sum exp(beta [J(M) - J(q')]))", [(P + "objective.py", r"^def nll_f3")], "unit (e) reports it",
     "done (reported)"),
    ("F2", "Fix-4: sum_q w_q log(1 + exp(beta [Phi(M) - Phi(q) + Delta_q]))", [(P + "objective.py", r"^def nll_fix4")],
     "unit (e)", "done"),
    ("G1", "10 cm grid; V_Delta = Swept(Q0) minus (Swept(M) dilated by m)", [(P + "stage1.py", r"^def v_delta")],
     "unit (a)-(d) stage1 records", "done"),
    ("G2", "convex problem in w: NLL + KKT LS + lambda1 |w|_1", [(P + "stage1.py", r"^def solve"),
                                                                (P + "kktterm.py", r"^def stage1_quadratic")],
     "projected-gradient norm and KKT residual of w in each record", "done"),
    ("G3", "active voxels (w > 0.05 max w) -> <= 3 boxes; grounded and overhead topologies",
     [(P + "stage1.py", r"^def components"), (P + "run.py", r"^def inits")], "unit (a), (b)", "done"),
    ("H1", "Adam ~200 steps x 8 restarts", [(P + "stage2.py", r"^HP2 = "), (P + "stage2.py", r"^def optimize")],
     "unit records (hist)", "done"),
    ("H2", "4 primitives: grounded; 2-post bridge (z0 lift <= 15 cm, slim depth); 4-leg table (outward); "
           "cantilever (wall >= 1 m, aspect <= 0.8)", [(P + "stage2.py", r"^class Scenes"), (P + "stage2.py", r"^def r_phys")],
     "unit (a)", "done"),
    ("H3", "objective: NLL + small KKT + gamma_D [delta - pen_D]_+ + lambda0 K (K = number of structures) + lambda_phys "
           "R_phys + lambda_sup C_sup + barrier gamma sum max(0, m_target + eps - s)^2, eps = 5 mm",
     [(P + "stage2.py", r"^def objective"), (P + "stage2.py", r"^EPS = "), (P + "stage2.py", r"small KKT term")],
     "unit (a)-(e); selfcheck:REV.dmargin_positive_when_D_unblocked", "done"),
    ("H4", "rho homotopy 0.60 -> 0.25; transverse (v) before along-path (u)", [(P + "stage2.py", r"rho = hp\[\"rho0\"\]"),
                                                                               (P + "stage2.py", r"u_freeze")],
     "code reading", "done"),
    ("H5", "corridor sealing (limit from the outermost box incl. supports; no overlap with other structures or room "
           "walls; cantilever reach / wall length kept <= 0.8); symmetric two-wall gap for yaw",
     [(P + "stage2.py", r"^def seal"), (P + "stage2.py", r"^def _grow_y"), (P + "run.py", r"^def gap_candidate")],
     "selfcheck:REV.seal_aspect_and_walls; unit renders", "done"),
    ("H6", "100 Hz verify; face-normal shrink for < 1 cm (face from the closest point, supports follow); reject "
           "thickness < 4 cm or a box overlap deeper than 1 cm (R11)",
     [(P + "stage2.py", r"^def shrink_verify"), (P + "stage2.py", r"^def _face_toward"), (P + "stage2.py", r"^def finalize")],
     "selfcheck:H.shrink_verify, REV.shrink_one_step_bottom_face", "done"),
    ("I1", "SVGD P = 6 (3 grounded + 3 overhead/hybrid), target exp(-gamma L), RBF kernel",
     [(P + "svgd.py", r"^def run"), (P + "svgd.py", r"^def rbf"), (P + "run.py", r"spec I: P = 6 particles")],
     "unit --mode svgd", "done (last)"),
    ("I2", "3-6 distinct verified scenes per window; m_target ~ U(0.055, 0.14), one draw per window shared by all "
           "restarts / particles",
     [(P + "run.py", r"m_target = torch.full"), (P + "svgd.py", r"^def distinct")], "unit --mode svgd (distinct count)",
     "done"),
    ("I3", "PF-SVGD = all particles; PF-MAP = best particle", [(P + "run.py", r"best = min\(good"),
                                                               (P + "run.py", r"rec\[\"svgd\"\] = dict")],
     "unit --mode svgd", "done"),
    ("J1", "masked checks (relaxed part / frame mask +-2 frames) vs MAIN boxes; pen_q = max [-d]_+",
     [(P + "explain.py", r"^def masked_pen"), (P + "cf.py", r"^def dev_mask")],
     "selfcheck:REV.masked_check_ignores_supports; unit (a)-(d) explain records", "done"),
    ("J2", "REJECT distinct from FAIL: coverage c_q (tau_a 0.4), R2_KKT (optimal alpha >= 0), alignment",
     [(P + "explain.py", r"^def explain"), (P + "explain.py", r"^def coverage"), (P + "explain.py", r"^def alignment")],
     "unit (d)", "done"),
    ("J2b", "spec reading: theta* = empty (every structure switched off) is in the MAP domain; c_bar(empty) = 0 -> REJECT, "
            "not FAIL (also for an empty Stage 1); FAIL = no verified non-empty scene and no empty optimum",
     [(P + "run.py", r"empty = \[c for c in cands"), (P + "run.py", r"^def _empty_map")], "unit (d) --mode svgd (was FAIL before this fix)", "done (fix at checkpoint A)"),
    ("J3", "thresholds (c 0.65, R2 0.25, align 0.20) calibrated on TRAIN COS vs TRAIN gestures", [(P + "explain.py", r"^REJ = ")],
     "after checkpoint A (tuning step)", "defaults only"),
    ("J4", "clip-name filter only as a separately reported complement", [], "not used anywhere in pfv2", "done"),
    ("K1", "no premature break (all restarts / seeds evaluated)", [(P + "run.py", r"for r in range\(sc.B\)")], "code reading",
     "done"),
    ("K2", "overlap checks include supports; overlap barrier in the optimiser (R10, support-support pairs included); "
           "the final scene is rejected for an overlap deeper than 1 cm (R11)",
     [(P + "stage2.py", r"^def overlap_barrier"), (P + "stage2.py", r"^def _no_overlap"), (P + "stage2.py", r"^def overlaps")],
     "selfcheck:REV.seal_aspect_and_walls, REV.overlap_tolerance_1cm; unit records (finalize.overlap_ok, overlap_max)",
     "done"),
    ("K3", "100 Hz everywhere (verify, masked pen)", [(P + "explain.py", r"qu = upsample"), (P + "stage2.py", r"v = verify\(")],
     "selfcheck:K.100Hz_sizes", "done"),
    ("K4", "same thickness rule for old and new (hard in the parametrisation: every half extent >= 2.05 cm)",
     [(P + "stage2.py", r"thick_ok = "), (P + "stage2.py", r"^HMIN = ")], "applies in the eval step", "done"),
    # bug fixes after the Neon code review (2026-12-03; verified items of neon_code_review_verification.md)
    ("R1", "review fix 1: supports emitted with role 'support'; masked check / alignment see main elements only; "
           "thickness, R2_KKT, final NLL, unit checks and the SAT audit see main + support",
     [(P + "stage2.py", r"role=\"support\" if j > 0"), (P + "run.py", r"r2f = "), ("scripts/pfv2_unit.py", r"^def main_boxes")],
     "selfcheck:REV.masked_check_ignores_supports", "fixed"),
    ("R2", "review fix 2: D margin on valid non-support rows only; an off structure cannot block D "
           "(s_eff = s + (1 - w) 2 m); pen floored at -1 m",
     [(P + "stage2.py", r"keepD = val"), (P + "stage2.py", r"^OFF_SHIFT = ")],
     "selfcheck:REV.dmargin_positive_when_D_unblocked", "fixed"),
    ("R3", "review fix 3: empty Stage 1 -> REJECT (empty_theta), not FAIL", [(P + "run.py", r"empty Stage 1 = theta")],
     "code reading (no unit case has an empty Stage 1)", "fixed"),
    ("R4", "review fix 4: one m_target per window, shared by restarts / particles", [(P + "run.py", r"m_target = torch.full")],
     "unit records (rec['m_target'])", "fixed"),
    ("R5", "review fix 5: MDL counts structures; candidates ranked by L of the kept (binarised) boxes",
     [(P + "stage2.py", r"mdl = bx\[\"w\"\].sum\(1\)"), (P + "stage2.py", r"^def kept"), (P + "run.py", r"stage2.kept\(sc\)")],
     "unit records (L = kept, L_soft = tau1)", "fixed"),
    ("R6", "review fix 6: 4 cm thickness hard in the parametrisation (half extent >= 2.05 cm for slabs, posts, legs, walls)",
     [(P + "stage2.py", r"^HMIN = "), (P + "stage2.py", r"hu, hv = HMIN \+")], "unit records (thick_ok rejects)", "fixed"),
    ("R7", "review fix 7: shrink face from the closest point (-ds/dc), supports follow a moved slab face",
     [(P + "stage2.py", r"^def _face_toward"), (P + "stage2.py", r"^def _shrink_face")],
     "selfcheck:REV.shrink_one_step_bottom_face", "fixed"),
    ("R8", "review fix 8: seal keeps the cantilever aspect, measures the limit from the outermost box, never overlaps a room "
           "wall; finalize gets a hard overlap check (tolerance revised to 1 cm in R11)",
     [(P + "stage2.py", r"^def _grow_y"), (P + "stage2.py", r"^def overlaps")], "selfcheck:REV.seal_aspect_and_walls",
     "fixed"),
    ("R9", "review fix 9: Sweeper index clamped to [0, shape - 1]", [(P + "grid.py", r"torch.minimum\(idx.clamp_min")],
     "selfcheck:REV.frame_max_at_zmax", "fixed"),
    ("R10", "parent decisions after the fixes: overlap barrier gamma sum max(0, eps_o - sep)^2, eps_o = 5 mm, gamma = "
            "the clearance barrier's (1e4), over boxes of distinct structures, support-support pairs inside one structure "
            "(legs, posts; revised) and structure / room-wall pairs, never a slab and its own supports; it replaces the "
            "soft overlap penalty in R_phys; the window's room walls drawn once before Stage 2",
     [(P + "stage2.py", r"^def overlap_barrier"), (P + "stage2.py", r"pair = \(sid\[i\] != sid\[j\]\)\[None\] \| \(sup"),
      (P + "stage2.py", r"ovb = overlap_barrier"), (P + "stage2.py", r"^def window_walls"),
      (P + "run.py", r"walls = stage2.window_walls")],
     "selfcheck:REV.overlap_barrier_margin; unit records (parts.ovl_barrier)", "done"),
    ("R11", "parent decision, revised: finalize rejects only an overlap deeper than OVERLAP_TOL = 1 cm (the verify-shrink "
            "scale; COS has no overlap check and static MuJoCo boxes do not collide), on every pair overlaps() checks "
            "(structure vs other structures, room walls, distractors; supports of one structure vs each other); the "
            "scene's max overlap is logged (finalize.overlap_max)",
     [(P + "stage2.py", r"^OVERLAP_TOL = "), (P + "stage2.py", r"overlaps\(allb, tol=OVERLAP_TOL\)"),
      (P + "stage2.py", r"overlap_max=max\(0., -overlap_min\)")],
     "selfcheck:REV.overlap_tolerance_1cm; unit records (finalize.overlap_max); overlap histogram", "done"),
    # interpretations approved by the parent (2026-12-03)
    ("Q1", "interpretation, approved by parent 2026-12-03: barrier / Phi sums on 25 Hz optimisation frames inside Adam; "
           "exact 100 Hz verify + face-normal shrink after (idea doc §1.3 wording; Fix-4's 100 Hz constraint holds for "
           "every emitted scene because the post-check is hard). Conditions: explanation re-checked after a shrink, "
           "per-window shrink log, re-optimise with a 100 Hz barrier if > 5 % shrink / > 2 % verify rejects on tuning",
     [(P + "run.py", r"FSTEP = 2"), (P + "run.py", r"parent condition Q1\(a\)"), (P + "run.py", r"parent condition Q1\(b\)")],
     "rec['shrink'], rec['map']['nll_gain']; (c) at tuning", "approved"),
    ("Q2", "interpretation, approved by parent 2026-12-03: the 11 body boxes use the separating-axis value "
           "(= collision.box_box_separation, the verifier's geometry) in barrier and Phi; idea doc §1.1 allows the 35 "
           "proxy primitives", [(P + "geom.py", r"^def box_box_sat\("), ("scripts/pfv2_sat_audit.py", r"^def pairs_stats")],
     "selfcheck:D.sat_exact_face_separated; sat_audit.json (edge-edge share, gap to exact on 5 real windows)", "approved"),
    ("Q3", "interpretation, approved by parent 2026-12-03: C_sup = summed support-box volume / 2.5e-3 m^3 "
           "(5 x 5 x 100 cm post), unitless; the docs name C_sup without a definition and a box count would double-count "
           "lambda0 K; lambda_sup tuned on TRAIN", [(P + "stage2.py", r"^SUP_REF = ")], "code reading", "approved"),
    ("Q4", "interpretation (docs allow it): body-space J0 over 57 body points", [(P + "kkt.py", r"^def j0")], "-", "allowed"),
    ("Q5", "interpretation, accepted by parent: gait_bank_v2 = v1 selection rule + Fix-1 QC as pass condition, TRAIN "
           "takes only", [("scripts/pfv2_build.py", r"^def cmd_bank")], "selfcheck:A.bank_v2_qc_all_pass", "accepted"),
]


def where(f, rx):
    lines = (ROOT / f).read_text().splitlines()
    for i, l in enumerate(lines, 1):
        if re.search(rx, l):
            return f"{f}:{i}"
    return f"{f}:?({rx})"


def main():
    sc = json.load(open(V2 / "selfcheck.json")) if (V2 / "selfcheck.json").exists() else {}
    print("| id | spec item | code | check | status |\n|---|---|---|---|---|")
    for i, txt, locs, chk, st in ITEMS:
        code = "<br>".join(where(f, rx) for f, rx in locs) or "-"
        names = re.findall(r"selfcheck:([\w.]+(?:, [A-Z]+\.[\w.]+)*)", chk)
        if names:
            ks = [k.strip() for k in names[0].split(",")]
            chk += " (" + ", ".join(f"{k} {'PASS' if sc.get(k, {}).get('ok') else 'FAIL' if k in sc else 'not run'}" for k in ks) + ")"
        print(f"| {i} | {txt} | {code} | {chk} | {st} |")


if __name__ == "__main__":
    sys.exit(main())
