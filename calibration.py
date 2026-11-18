"""Calibration: does the simulator reproduce real 2023-2026 IPL innings?

A league-average attack (synthetic "League Average" bowler every over, neutral
venue, league-average batters) is simulated and compared with real
full-length (not rain-shortened) innings.

Step 1 - raw simulator check. The ball-by-ball model alone makes innings too
alike: its spread of first-innings totals is narrower than reality, so it
under-produces big chases and overstates how often 200 is defended.

Step 2 - fix: a match-conditions random effect (see match_engine.py). Each
simulated innings draws theta ~ Normal(mu, sigma) and tilts every ball's
outcome probabilities by exp(theta * runs). mu and sigma are fitted on ONE
thing only - the mean and standard deviation of real first-innings totals -
and saved to data/sim_calibration.json.

Step 3 - out-of-sample validation on what the optimizer needs: real chase
success rates by target (second innings, not used in the fit).
"""

import json
from itertools import product

import numpy as np
import pandas as pd

from match_engine import (CALIBRATION_PATH, DATA_PATH, LEAGUE_AVG, chase_success_model,
                          load_context, simulate_innings)

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

N_FIT = 2500
N_CHECK = 10_000
SEED = SM_SEED
TARGET = 200
BAND = (195, 205)
MU_GRID = np.round(np.arange(-0.01, 0.0301, 0.004), 4)
SIGMA_GRID = np.round(np.arange(0.0, 0.0801, 0.008), 4)
ATTACK = [LEAGUE_AVG] * 20


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / (n + SM_EPS)
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def real_innings() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH, columns=["match_id", "innings", "total_runs", "target",
                                             "is_rain_shortened", "is_wicket"])
    df = df[~df["is_rain_shortened"]]
    return df.groupby(["match_id", "innings"]).agg(
        runs=("total_runs", "sum"), wickets=("is_wicket", "sum"), target=("target", "first")).reset_index()


def fit(ctx, real_mean: float, real_sd: float) -> tuple[float, float]:
    best = None
    for mu, sigma in product(MU_GRID, SIGMA_GRID):
        ctx.tilt_mu, ctx.tilt_sigma = float(mu), float(sigma)
        runs = simulate_innings(ctx, ATTACK, 1, None, 1.0, N_FIT, SEED)["runs"]
        loss = (runs.mean() - real_mean) ** 2 + (runs.std() - real_sd) ** 2
        if best is None or loss < best[0]:
            best = (loss, float(mu), float(sigma))
    return best[1], best[2]


def innings1_table(ctx, r1: pd.DataFrame) -> pd.Series:
    s = simulate_innings(ctx, ATTACK, 1, None, 1.0, N_CHECK, SEED)
    q = [10, 25, 50, 75, 90]
    return pd.Series([s["runs"].mean(), s["runs"].std(), *np.percentile(s["runs"], q), s["wickets"].mean()],
                     index=["mean total", "sd total", *[f"p{x} total" for x in q], "mean wickets"])


def main() -> None:
    real = real_innings()
    r1, r2 = real[real["innings"] == 1], real[real["innings"] == 2]
    chase_model = chase_success_model()
    ctx = load_context(calibrated=False)

    print("=" * 100)
    print("CALIBRATION: league-average attack + batters in the simulator vs real 2023-2026 innings")
    print("=" * 100)

    raw = innings1_table(ctx, r1)
    print(f"Fitting match-conditions effect on innings-1 totals (real mean {r1['runs'].mean():.1f}, "
          f"sd {r1['runs'].std():.1f}; {len(MU_GRID) * len(SIGMA_GRID)} grid points)...")
    mu, sigma = fit(ctx, r1["runs"].mean(), r1["runs"].std())
    CALIBRATION_PATH.write_text(json.dumps({"tilt_mu": mu, "tilt_sigma": sigma,
                                            "fitted_on": "2023-2026 full-length first-innings totals"}))
    print(f"  mu = {mu:+.4f}, sigma = {sigma:.4f}  -> saved to {CALIBRATION_PATH}")
    ctx.tilt_mu, ctx.tilt_sigma = mu, sigma
    cal = innings1_table(ctx, r1)

    q = [10, 25, 50, 75, 90]
    real_t = pd.Series([r1["runs"].mean(), r1["runs"].std(), *np.percentile(r1["runs"], q), r1["wickets"].mean()],
                       index=raw.index)
    print(f"\n1) Innings 1 totals ({len(r1)} real innings; {N_CHECK:,} simulated) - the fit target")
    print(pd.DataFrame({"real": real_t, "sim raw": raw, "sim calibrated": cal}).to_string(
        float_format=lambda x: f"{x:.1f}"))

    # Chasing 200: out-of-sample check
    band = r2[r2["target"].between(*BAND)]
    k = int((band["runs"] >= band["target"]).sum())
    lo, hi = wilson(k, len(band))
    logit_200 = chase_model.predict_proba([[TARGET]])[0, 1]
    ctx_raw = load_context(calibrated=False)
    sims = {"raw": simulate_innings(ctx_raw, ATTACK, 2, TARGET, 1.0, N_CHECK, SEED),
            "calibrated": simulate_innings(ctx, ATTACK, 2, TARGET, 1.0, N_CHECK, SEED)}
    print(f"\n2) Chase success at target {TARGET} (out of sample: innings 2 wasn't used in the fit)")
    print(f"  Real, targets {BAND[0]}-{BAND[1]}:        {100 * k / len(band):5.1f}%  "
          f"({k}/{len(band)} chases, 95% CI {100 * lo:.1f}-{100 * hi:.1f}%)")
    print(f"  Real, logistic fit at {TARGET}:        {100 * logit_200:5.1f}%  (all {len(r2)} full-length chases)")
    for name, s in sims.items():
        rate = (s["runs"] >= TARGET).mean()
        verdict = "inside" if lo <= rate <= hi else "OUTSIDE"
        print(f"  Simulated, {name:<10} league attack: {100 * rate:5.1f}%  (+/- {196 * np.sqrt(rate * (1 - rate) / N_CHECK):.1f};"
              f" {verdict} the real 95% CI) -> defend rate {100 * (1 - rate):.1f}%")

    rows = []
    for t in range(160, 241, 20):
        real_band = r2[r2["target"].between(t - 10, t + 9)]
        rows.append({
            "target": t,
            "sim raw %": 100 * (simulate_innings(ctx_raw, ATTACK, 2, t, 1.0, 4000, SEED)["runs"] >= t).mean(),
            "sim calibrated %": 100 * (simulate_innings(ctx, ATTACK, 2, t, 1.0, 4000, SEED)["runs"] >= t).mean(),
            "real logistic %": 100 * chase_model.predict_proba([[t]])[0, 1],
            "real raw % (t-10..t+9)": 100 * (real_band["runs"] >= real_band["target"]).mean(),
            "real n": len(real_band),
        })
    print("\n3) Chase success by target")
    print(pd.DataFrame(rows).set_index("target").to_string(float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()
