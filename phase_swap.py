"""Phase-swap test: which phase of the engine's plan drives its WPA?

Baseline: the "Captain (data-led)" template. Each test plan takes the
engine's MOST CONSISTENT sequence (seed_ensemble.py) for one phase only:
  1. Powerplay swap  - engine overs 1-6,  captain elsewhere
  2. Middle swap     - engine overs 7-15, captain elsewhere
  3. Death swap      - engine overs 16-20, captain elsewhere
Plus the full engine plan for reference.

Repair: a straight splice breaks the 4-over quota (e.g. the engine's
powerplay gives Burger and Archer 3 overs each). So the swapped phase is
fixed, and the rest of the plan is the LEGAL plan (4 overs each, no
consecutive overs) that changes as few of the captain's other overs as
possible - solved exactly as an integer program. When several repairs tie,
all of them (up to MAX_TIES) are tested and the swap's value is their mean.

Evaluation: all five seed models from seed_ensemble.py, each with its own
calibration, N_FINAL fresh chases per plan per model (common random
numbers). WPA = plan win % - captain win %; mean over the 5 models, with
the per-model values and the spread across models.
"""

import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from match_engine import chase_success_model, load_context
from pitch_wpa import INNINGS, captain_plans
from rr_optimizer import (BOWLERS, DEFEND_TARGET, FINAL_SEED, N_FINAL, N_OVERS, VENUE, check_schedule,
                          fmt_schedule, paired_diff, win_prob)

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

RESULTS_PATH = Path("data") / "seed_ensemble_results.json"
MODEL_DIR = Path("models")
PHASES = {"Powerplay swap (engine 1-6)": range(0, 6),
          "Middle swap (engine 7-15)": range(6, 15),
          "Death swap (engine 16-20)": range(15, 20)}
MAX_TIES = 8
NB = len(BOWLERS)


def var(b: int, o: int) -> int:
    return b * N_OVERS + o


def repairs(captain: list[str], engine: list[str], fixed: range) -> tuple[list[list[str]], int]:
    """All minimum-change legal plans (up to MAX_TIES) that keep engine overs in `fixed`."""
    n = NB * N_OVERS
    rows, lo, hi = [], [], []

    def add(coefs: dict, l: float, h: float):
        r = np.zeros(n)
        for k, v in coefs.items():
            r[k] = v
        rows.append(r), lo.append(l), hi.append(h)

    for o in range(N_OVERS):
        add({var(b, o): 1 for b in range(NB)}, 1, 1)
    for b in range(NB):
        add({var(b, o): 1 for o in range(N_OVERS)}, 4, 4)
        for o in range(N_OVERS - 1):
            add({var(b, o): 1, var(b, o + 1): 1}, 0, 1)
    lb, ub = np.zeros(n), np.ones(n)
    for o in fixed:
        lb[var(BOWLERS.index(engine[o]), o)] = 1
    # Maximise agreement with the captain outside the fixed phase.
    c = np.zeros(n)
    for o in range(N_OVERS):
        if o not in fixed:
            c[var(BOWLERS.index(captain[o]), o)] = -1

    sols, best = [], None
    while len(sols) < MAX_TIES:
        cons = LinearConstraint(np.array(rows), lo, hi)
        res = milp(c, constraints=cons, integrality=np.ones(n), bounds=Bounds(lb, ub))
        if res.status != 0:
            break
        obj = round(res.fun)
        if best is None:
            best = obj
        if obj > best:
            break                                   # no more ties at the minimum
        x = np.round(res.x).astype(int)
        plan = [BOWLERS[next(b for b in range(NB) if x[var(b, o)])] for o in range(N_OVERS)]
        sols.append(plan)
        on = np.flatnonzero(x)
        add({k: 1 for k in on}, 0, N_OVERS - 1)     # exclude this exact plan next time
    changed = (N_OVERS - len(fixed)) + best         # captain overs (outside phase) that had to change
    return sols, changed


def load_models(base_ctx) -> list:
    meta = json.loads(RESULTS_PATH.read_text())["per_seed"]
    ctxs = []
    for k, m in enumerate(meta):
        with open(MODEL_DIR / f"lgbm_seed{k}.pkl", "rb") as f:
            model = pickle.load(f)
        ctxs.append(replace(base_ctx, model=model, classes=list(model.classes_),
                            tilt_mu=m["tilt_mu"], tilt_sigma=m["tilt_sigma"]))
    return ctxs


def diff_overs(a: list[str], b: list[str]) -> str:
    return ", ".join(str(o + 1) for o in range(N_OVERS) if a[o] != b[o]) or "none"


def main() -> None:
    base_ctx = load_context()
    venue_mult = float(base_ctx.venue_multiplier[VENUE])
    chase_model = chase_success_model()
    captain = captain_plans(base_ctx)["Captain (data-led)"]
    engine = json.loads(RESULTS_PATH.read_text())["consistent_plan"]
    ctxs = load_models(base_ctx)

    tests = {}
    for name, fixed in PHASES.items():
        sols, changed = repairs(captain, engine, fixed)
        for s in sols:
            check_schedule(s, "A")
            assert all(s[o] == engine[o] for o in fixed)
        tests[name] = {"plans": sols, "repaired": changed}

    plans = [captain, engine] + [p for t in tests.values() for p in t["plans"]]
    evals = [win_prob(c, plans, INNINGS, DEFEND_TARGET, venue_mult, chase_model, N_FINAL, FINAL_SEED)
             for c in ctxs]

    def wpa(j: int) -> np.ndarray:
        """Per model: (WPA points, 95% half-width) of plan j vs the captain (plan 0)."""
        return np.array([[100 * x for x in paired_diff(e["win"][0], e["win"][j])] for e in evals])

    print("=" * 112)
    print(f"PHASE-SWAP TEST - RR defending {DEFEND_TARGET} at {VENUE}, Rule A")
    print(f"5 seed models x {N_FINAL:,} fresh chases per plan, same random numbers for every plan")
    print("=" * 112)
    print(f"Captain (data-led):   {fmt_schedule(captain)}")
    print(f"Engine (consistent):  {fmt_schedule(engine)}")

    rows = []
    full = wpa(1)
    j = 2
    for name, t in tests.items():
        per_plan = []
        print(f"\n{name}: {len(t['plans'])} minimum repair(s), {t['repaired']} captain over(s) "
              f"outside the phase had to change")
        for p in t["plans"]:
            w = wpa(j)
            per_plan.append(w[:, 0])
            print(f"  {fmt_schedule(p)}\n    overs changed vs captain: {diff_overs(p, captain)} | "
                  f"WPA mean {w[:, 0].mean():+.2f} (models: " + ", ".join(f"{v:+.2f}" for v in w[:, 0]) + ")")
            j += 1
        per_model = np.mean(per_plan, axis=0)          # tie-averaged, per model
        rows.append({"plan": name, "WPA (pts, mean of 5 models)": per_model.mean(),
                     "sd across models": per_model.std(ddof=1), "min": per_model.min(), "max": per_model.max(),
                     "share of full engine gain %": 100 * per_model.mean() / full[:, 0].mean(),
                     "repairs tested": len(t["plans"])})
    rows.append({"plan": "Full engine plan (all phases)", "WPA (pts, mean of 5 models)": full[:, 0].mean(),
                 "sd across models": full[:, 0].std(ddof=1), "min": full[:, 0].min(), "max": full[:, 0].max(),
                 "share of full engine gain %": 100.0, "repairs tested": 1})

    print("\n" + "-" * 112)
    print("WPA vs Captain (data-led), points of win probability")
    print(pd.DataFrame(rows).set_index("plan").to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"\nPer-model 95% interval of each paired WPA: about +/-{np.mean(full[:, 1]):.2f} pts. "
          "Shares don't have to add to 100%: phases interact, and repairs change overs outside the phase.")
    print(f"Captain win % by model: " + ", ".join(f"{100 * e['win'][0].mean():.2f}" for e in evals))


if __name__ == "__main__":
    main()
