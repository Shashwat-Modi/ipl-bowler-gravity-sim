"""Seed-stability study: is the engine's edge (and its plan) robust to the
LightGBM training seed?

For each of 5 seeds (SM_SEED ... SM_SEED + 4):
  1. train the ball model (same features/params as train_model.py, only the
     random_state changes),
  2. re-fit the simulator's match-conditions calibration for that model
     (local grid around the main fit, same target: real innings-1 mean / sd),
  3. run the full optimizer (unrestricted, Rule A, defending 200 at Jaipur),
  4. evaluate optimal vs the two captain templates on N_FINAL fresh chases
     -> that seed's WPA.

Most consistent sequence: every seed's optimal plan and shortlist are pooled,
and every pooled plan is simulated under ALL five models. Stage 1 screens on
a separate seed; stage 2 re-runs the leaders on the fresh FINAL seed. The plan
with the highest average win % across the five models is the consistent pick;
its WPA is reported per model, with the mean and the spread across seeds.
"""

import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import train_model as tm
from match_engine import chase_success_model, LEAGUE_AVG, load_context, simulate_innings
from pitch_wpa import INNINGS, captain_plans
from rr_optimizer import (DEFEND_TARGET, FINAL_SEED, N_FINAL, VENUE, check_schedule, fmt_schedule,
                          optimise, paired_diff, win_prob)

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

SEEDS = [SM_SEED + k for k in range(5)]
MODEL_DIR = Path("models")
RESULTS_PATH = Path("data") / "seed_ensemble_results.json"
CAL_N, CAL_SEED = 2500, SM_SEED + 100
MU_GRID = np.round(np.arange(-0.002, 0.0181, 0.004), 4)
SIGMA_GRID = np.round(np.arange(0.024, 0.0561, 0.008), 4)
TOP_PER_SEED = 5
CROSS_SCREEN_N, CROSS_SCREEN_SEED = 5000, SM_SEED + 200
CROSS_FINALISTS = 6


def train(df: pd.DataFrame, seed: int):
    tm.PARAMS["random_state"] = seed
    test, valid, train_ = (df[df["season"] == tm.TEST_SEASON], df[df["season"] == tm.VALID_SEASON],
                           df[df["season"] < tm.VALID_SEASON])
    model = tm.fit(train_, valid, tm.FEATURES)
    loss = log_loss(test["outcome"], model.predict_proba(test[tm.FEATURES]), labels=list(model.classes_))
    return model, loss


def calibrate(ctx, real_mean: float, real_sd: float) -> tuple[float, float]:
    best = None
    for mu in MU_GRID:
        for sigma in SIGMA_GRID:
            c = replace(ctx, tilt_mu=float(mu), tilt_sigma=float(sigma))
            runs = simulate_innings(c, [LEAGUE_AVG] * 20, 1, None, 1.0, CAL_N, CAL_SEED)["runs"]
            loss = (runs.mean() - real_mean) ** 2 + (runs.std() - real_sd) ** 2
            if best is None or loss < best[0]:
                best = (loss, float(mu), float(sigma))
    return best[1], best[2]


def real_innings1() -> pd.Series:
    df = pd.read_parquet(tm.DATA_PATH, columns=["match_id", "innings", "total_runs", "is_rain_shortened"])
    df = df[(df["innings"] == 1) & ~df["is_rain_shortened"]]
    return df.groupby("match_id")["total_runs"].sum()


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = tm.prepare(pd.read_parquet(tm.DATA_PATH))
    r1 = real_innings1()
    base_ctx = load_context()
    venue_mult = float(base_ctx.venue_multiplier[VENUE])
    chase_model = chase_success_model()
    captains = captain_plans(base_ctx)
    cap_names = list(captains)

    per_seed, ctxs, pool = [], [], {}
    for k, seed in enumerate(SEEDS):
        model, loss = train(df, seed)
        with open(MODEL_DIR / f"lgbm_seed{k}.pkl", "wb") as f:
            pickle.dump(model, f)
        ctx = replace(base_ctx, model=model, classes=list(model.classes_))
        assert ctx.classes == base_ctx.classes, "class order changed between seeds"
        mu, sigma = calibrate(ctx, r1.mean(), r1.std())
        ctx = replace(ctx, tilt_mu=mu, tilt_sigma=sigma)
        ctxs.append(ctx)

        opt = optimise(ctx, "A", INNINGS, venue_mult, DEFEND_TARGET, chase_model)
        plans = [captains[n] for n in cap_names] + [opt["schedule"]]
        final = win_prob(ctx, plans, INNINGS, DEFEND_TARGET, venue_mult, chase_model, N_FINAL, FINAL_SEED)
        wins = final["win"].mean(axis=1)
        wpa = {n: paired_diff(final["win"][i], final["win"][-1]) for i, n in enumerate(cap_names)}
        per_seed.append({"seed": seed, "test_logloss": loss, "trees": int(model.n_estimators),
                         "tilt_mu": mu, "tilt_sigma": sigma, "optimal": opt["schedule"],
                         "optimal_win": float(wins[-1]),
                         **{f"{n} win": float(wins[i]) for i, n in enumerate(cap_names)},
                         **{f"WPA vs {n}": float(wpa[n][0]) for n in cap_names},
                         **{f"WPA vs {n} ci": float(wpa[n][1]) for n in cap_names}})
        for s, _ in sorted(opt["shortlist"], key=lambda t: -t[1])[:TOP_PER_SEED]:
            pool.setdefault(tuple(s), set()).add(k)
        pool.setdefault(tuple(opt["schedule"]), set()).add(k)
        print(f"seed {seed}: test log loss {loss:.4f} ({model.n_estimators} trees), mu {mu:+.4f} sigma {sigma:.4f}, "
              f"optimal {100 * wins[-1]:.2f}% | WPA vs captains "
              + ", ".join(f"{100 * wpa[n][0]:+.2f}" for n in cap_names), flush=True)

    # Cross-evaluate every pooled plan under every model.
    plans = [list(p) for p in pool]
    for p in plans:
        check_schedule(p, "A")
    screen = np.array([win_prob(c, plans, INNINGS, DEFEND_TARGET, venue_mult, chase_model,
                                CROSS_SCREEN_N, CROSS_SCREEN_SEED)["win"].mean(axis=1) for c in ctxs])
    finalists = [plans[i] for i in np.argsort(-screen.mean(axis=0))[:CROSS_FINALISTS]]
    evals = [win_prob(c, [captains[n] for n in cap_names] + finalists, INNINGS, DEFEND_TARGET,
                      venue_mult, chase_model, N_FINAL, FINAL_SEED) for c in ctxs]
    fin_win = np.array([e["win"].mean(axis=1) for e in evals])       # (models, plans)
    n_cap = len(cap_names)
    mean_by_plan = fin_win[:, n_cap:].mean(axis=0)
    best = int(np.argmax(mean_by_plan))
    consistent = finalists[best]
    col = n_cap + best
    cons_wpa = {n: [paired_diff(e["win"][i], e["win"][col]) for e in evals] for i, n in enumerate(cap_names)}

    # ---------------------------------------------------------------- report
    t = pd.DataFrame(per_seed).set_index("seed")
    print("\n" + "=" * 112)
    print(f"SEED STABILITY - RR defending {DEFEND_TARGET} at {VENUE}, Rule A, {N_FINAL:,} fresh chases per plan per model")
    print("=" * 112)
    show = t[["test_logloss", "trees", "tilt_mu", "tilt_sigma", "optimal_win"]
             + [f"{n} win" for n in cap_names] + [f"WPA vs {n}" for n in cap_names]].copy()
    for c in show.columns:
        if c.endswith("win") or c.startswith("WPA"):
            show[c] = 100 * show[c]
    print("\n1) Each seed's own optimal plan vs the captain templates (win % and WPA in points)")
    print(show.to_string(float_format=lambda x: f"{x:.4f}" if abs(x) < 0.1 else f"{x:.2f}"))
    print("\nAverage across the 5 seeds (each seed's own optimal plan):")
    for n in cap_names:
        v = 100 * t[f"WPA vs {n}"]
        print(f"  WPA vs {n:<20} mean {v.mean():+.2f} pts | sd across seeds {v.std(ddof=1):.2f} | "
              f"range {v.min():+.2f} to {v.max():+.2f}")
    print(f"  Optimal win %: mean {100 * t['optimal_win'].mean():.2f}; captains: "
          + ", ".join(f"{n} {100 * t[f'{n} win'].mean():.2f}" for n in cap_names))
    print("\nEach seed's optimal sequence:")
    for seed, s in zip(t.index, t["optimal"]):
        print(f"  {seed}: {fmt_schedule(s)}")

    print(f"\n2) Most consistent sequence: {len(plans)} pooled plans scored under all 5 models "
          f"({CROSS_SCREEN_N:,}-chase screen), top {CROSS_FINALISTS} re-run on {N_FINAL:,} fresh chases")
    rows = []
    for j, p in enumerate(finalists):
        w = 100 * fin_win[:, n_cap + j]
        rows.append({"plan": fmt_schedule(p), "mean win %": w.mean(), "min win %": w.min(),
                     "sd across models": w.std(ddof=1),
                     "found by seeds": len(pool[tuple(p)])})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nMOST CONSISTENT SEQUENCE:\n  {fmt_schedule(consistent)}")
    print("  WPA of this one plan, under each of the 5 models:")
    for n in cap_names:
        d = [100 * x[0] for x in cons_wpa[n]]
        ci = [100 * x[1] for x in cons_wpa[n]]
        print(f"    vs {n:<20} " + "  ".join(f"{v:+.2f}" for v in d)
              + f"  -> mean {np.mean(d):+.2f} pts (per-model 95% CI about +/-{np.mean(ci):.2f}; "
                f"sd across models {np.std(d, ddof=1):.2f})")
    print(f"  Win %: mean {100 * fin_win[:, col].mean():.2f} | captains "
          + ", ".join(f"{n} {100 * fin_win[:, i].mean():.2f}" for i, n in enumerate(cap_names)))

    RESULTS_PATH.write_text(json.dumps({
        "per_seed": per_seed,
        "consistent_plan": consistent,
        "consistent_win_by_model": fin_win[:, col].tolist(),
        "captain_win_by_model": {n: fin_win[:, i].tolist() for i, n in enumerate(cap_names)},
        "consistent_wpa_by_model": {n: [x[0] for x in cons_wpa[n]] for n in cap_names},
    }, indent=2, default=list))
    print(f"\nSaved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
