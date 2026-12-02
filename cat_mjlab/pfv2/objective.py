"""Spec F: contrastive MaxEnt losses (Neon idea §1.2 Formulation 3; review Fix 4.2).

J(q; theta) = J0(q) + int Phi(q_t; theta) dt for M and every significant counterfactual q'.
  Formulation 3:  NLL = log(1 + sum_{q'} w_q' exp(beta [J(M) - J(q')]))     (w_q' = phase-averaging weights)
  Review Fix 4:   L   = sum_q w_q log(1 + exp(beta [Phi(M) - Phi(q) + Delta_q])),  Delta_q = J0(M) - J0(q)
Phi differences are taken on q's relaxed-part / frame mask (review Fix 1.2): pairs where q equals M cancel exactly, and
parts q does not relax are not allowed to explain it. Stage 1 and Stage 2 minimise the Fix-4 form (the review wins where
the two documents differ); both values are reported.
"""
from __future__ import annotations

import torch
import torch.nn.functional as Fn


def nll_fix4(dphi, delta, wq, beta):
    """dphi [B, Nq] = Phi_mask(M) - Phi_mask(q); delta [Nq]; wq [Nq] -> [B]."""
    return (wq[None] * Fn.softplus(beta * (dphi + delta[None]))).sum(-1)


def nll_f3(dphi, delta, wq, beta):
    """log(1 + sum_q w_q exp(beta (J(M) - J(q)))) -> [B]."""
    z = beta * (dphi + delta[None]) + torch.log(wq.clamp_min(1e-12))[None]
    zero = torch.zeros(z.shape[0], 1, dtype=z.dtype)
    return torch.logsumexp(torch.cat([zero, z], 1), 1)
