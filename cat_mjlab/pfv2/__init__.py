"""PF v2: potential-field inverse obstacle placement implemented as specified by Gemini Neon
(artifacts lit-obstacle-fields/gemini_neon_potential_field_idea.md §1.1-1.3, §4-6, and pf-obstacles/neon_review_of_results.md
§1g, Fixes 1-5, §4). Spec items A-K and their conformance checks: docs/cos_pf_v2.md.

Modules
  motion   A   gait bank v2 (Fix-1 QC), path speed, elastic default path p̄*, D_geo at 4 phases, null-walk selection
  geom     D   exact box SDF, signed clearance of the 35 proxy primitives to boxes (differentiable), phi
  cf       B   counterfactual ensemble Q(M) with relaxed-part / frame masks
  sig      C   walking null, sustained-excursion statistic, GPD tail, Holm-Bonferroni, arm null + core occupancy
  kkt      E   body-space J0, Jacobians, contact projection, KKT residual, R^2_KKT
  objective F  contrastive MaxEnt NLL (Formulation 3 and the review's Fix-4 form)
  stage1   G   V_delta on a 10 cm grid, convex non-negative problem in voxel weights, active-voxel components
  stage2   H,I universal support primitives, batched Adam with rho-homotopy, sealing, SVGD, verification
  explain  J   masked blocking, temporal coverage, R^2_KKT, alignment, REJECT
  run          one window end to end
"""
