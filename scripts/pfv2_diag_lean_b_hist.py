#!/usr/bin/env python3
"""Diagnostic (no method change): unit (b) lean, Stage-2 history of the overlap barrier for restarts 0 and 1 (are the
residual mm overlaps an equilibrium or the 200-step budget?). Needs ~/nat_data/pfgen/v2/unit_lean_ob/b.npz.
Output: ~/nat_data/pfgen/v2/fix_review/diag_lean_b_hist.json."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cat_mjlab.pfv2 import run, sig
V2 = Path.home() / "nat_data/pfgen/v2"
torch.set_num_threads(4)
res = json.load(open(V2 / "unit_lean_ob/results.json"))
bank = pickle.load(open(V2 / "gait_bank_v2.pkl", "rb"))
ctx = run.Ctx(bank=bank, null=sig.Null.from_dict(json.load(open(V2 / "null.json"))))
hp = dict(run.HP, kkt=False)
M = np.load(V2 / "unit_lean_ob/b.npz")["M"]
rec, aux = run.run_window(ctx, M, "unit_b", take=res["cycle_take"], hp=hp)
out = {"outcome": rec["outcome"], "hist": [{k: (v[:2] if isinstance(v, list) else v) for k, v in h.items()
                                             if k in ("it", "L", "ovl_barrier", "barrier", "nll", "phys", "dmargin")}
                                            for h in rec["hist"]]}
for c in rec["candidates"][:2]:
    out[f"r{c['restart']}"] = dict(L=c["L"], overlap_min=c["finalize"]["overlap_min"], ovb=c["parts"]["ovl_barrier"])
json.dump(out, open(V2 / "fix_review/diag_lean_b_hist.json", "w"), indent=1)
for h in out["hist"]:
    print(h["it"], "ovb", [f"{x:.2e}" for x in h["ovl_barrier"]], "L", [f"{x:.3f}" for x in h["L"]], "nll", [f"{x:.3f}" for x in h["nll"]])
print({k: v for k, v in out.items() if k.startswith("r")})
