"""Live win probability: is the engine's in-play chase probability calibrated?

A live WP number is only useful if "60%" really wins about 60% of the time.
Test set: every full-length 2026 chase (the ball model never trained on
2026). At the start of each over in CHECK_OVERS, the real state (runs, wickets,
balls, target, batters' balls faced, recent dots, venue) is handed to the
simulator, which plays out the rest of the chase N_PER_STATE times with
league-average bowlers and batters. Outcome: did the chase succeed?

Benchmark: a logistic WP model of the kind used on broadcasts
(runs needed, balls left, wickets in hand, required rate), fitted on
2023-25 chase states at the same overs and tested on 2026.

Reported: Brier score and log loss by over, and a calibration table
(predicted bucket vs actual success rate).
Caveat: the simulator's match-conditions calibration used first-innings
totals from 2023-26 (no second-innings outcomes), so 2026 is not perfectly
untouched by the simulator, but no chase result was used anywhere.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from match_engine import DATA_PATH, LEAGUE_AVG, MODEL_KIND, load_context, simulate_innings

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

CHECK_OVERS = [1, 4, 7, 10, 13, 16, 18, 19, 20]    # 1-based: state at the first ball of this over
N_PER_STATE = 2000
SEED = SM_SEED + 400
TEST_SEASON = 2026


def chase_states() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df[(df["innings"] == 2) & ~df["is_rain_shortened"]].copy()
    df = df.sort_values(["match_id", "legal_balls_before", "delivery"], kind="stable")
    df["wickets_before"] = df.groupby("match_id")["is_wicket"].cumsum() - df["is_wicket"]
    final = df.groupby("match_id").agg(total=("total_runs", "sum"), target=("target", "first"))
    final["won"] = np.where(final["total"] >= final["target"], 1.0,
                            np.where(final["total"] == final["target"] - 1, 0.5, 0.0))

    rows = []
    for mid, g in df.groupby("match_id", sort=False):
        g = g.reset_index(drop=True)
        cum = {}
        nsf_at = np.zeros(len(g))
        for i, r in enumerate(g.itertuples(index=False)):
            nsf_at[i] = cum.get(r.non_striker, 0)
            cum[r.batter] = cum.get(r.batter, 0) + int(r.is_ball_faced)
        g["nsf"] = nsf_at
        first = g.groupby("over").head(1).set_index("over")
        for over1 in CHECK_OVERS:
            if over1 - 1 not in first.index:
                continue
            r = first.loc[over1 - 1]
            rows.append({"match_id": mid, "season": r["season"], "over": over1, "score": r["runs_before"],
                         "wickets": r["wickets_before"], "legal": r["legal_balls_before"],
                         "sf": r["striker_balls_faced"], "nsf": r["nsf"],
                         "dot_pct": 0.0 if pd.isna(r["rolling_12_ball_dot_pct"]) else r["rolling_12_ball_dot_pct"],
                         "target": final.loc[mid, "target"], "venue_mult": r["venue_multiplier"],
                         "won": final.loc[mid, "won"]})
    st = pd.DataFrame(rows)
    st["runs_needed"] = st["target"] - st["score"]
    st["balls_left"] = 120 - st["legal"]
    st["wkts_in_hand"] = 10 - st["wickets"]
    return st


def logistic_features(st: pd.DataFrame) -> np.ndarray:
    rrr = 6 * st["runs_needed"] / st["balls_left"].clip(lower=1)
    return np.column_stack([st["runs_needed"], st["balls_left"], st["wkts_in_hand"], rrr,
                            st["wkts_in_hand"] * st["balls_left"] / 120, np.log1p(st["runs_needed"].clip(lower=0))])


def engine_wp(ctx, st: pd.DataFrame) -> np.ndarray:
    R = N_PER_STATE
    rep = lambda c: np.repeat(st[c].to_numpy(float), R)
    start = {k: rep(k) for k in ("score", "wickets", "legal", "sf", "nsf", "dot_pct", "target", "venue_mult")}
    out = simulate_innings(ctx, [LEAGUE_AVG] * 20, 2, 200, 1.0, len(st) * R, SEED, start=start)
    tgt = start["target"]
    won = np.where(out["runs"] >= tgt, 1.0, np.where(out["runs"] == tgt - 1, 0.5, 0.0))
    return won.reshape(len(st), R).mean(axis=1)


def scores(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    yb = (y >= 0.5).astype(int)                     # ties (rare) count as chase wins for scoring
    p = np.clip(p, 0.005, 0.995)
    return brier_score_loss(yb, p), log_loss(yb, p, labels=[0, 1])


def main() -> None:
    st = chase_states()
    train, test = st[st["season"] < TEST_SEASON], st[st["season"] == TEST_SEASON].copy()
    lr = LogisticRegression(max_iter=2000, C=10.0).fit(logistic_features(train), (train["won"] >= 0.5).astype(int))
    test["p_logistic"] = lr.predict_proba(logistic_features(test))[:, 1]

    ctx = load_context()
    parts = []
    for over1, g in test.groupby("over"):
        g = g.copy()
        g["p_engine"] = engine_wp(ctx, g)
        parts.append(g)
        print(f"  over {over1}: {len(g)} states simulated", flush=True)
    test = pd.concat(parts)

    print("=" * 100)
    print(f"LIVE WIN PROBABILITY CHECK - {TEST_SEASON} chases ({test['match_id'].nunique()} matches), "
          f"ball model: {MODEL_KIND}, {N_PER_STATE:,} sims per state")
    print(f"Benchmark: logistic WP model fitted on {len(train):,} 2023-25 chase states. Lower is better.")
    print("=" * 100)
    rows = []
    for over1, g in test.groupby("over"):
        be, le = scores(g["won"].to_numpy(), g["p_engine"].to_numpy())
        bl, ll = scores(g["won"].to_numpy(), g["p_logistic"].to_numpy())
        rows.append({"over": over1, "states": len(g), "Brier engine": be, "Brier logistic": bl,
                     "logloss engine": le, "logloss logistic": ll})
    be, le = scores(test["won"].to_numpy(), test["p_engine"].to_numpy())
    bl, ll = scores(test["won"].to_numpy(), test["p_logistic"].to_numpy())
    rows.append({"over": "all", "states": len(test), "Brier engine": be, "Brier logistic": bl,
                 "logloss engine": le, "logloss logistic": ll})
    print(pd.DataFrame(rows).set_index("over").to_string(float_format=lambda x: f"{x:.4f}"))

    # Paired bootstrap over matches for the overall Brier difference.
    rng = np.random.default_rng(SEED)
    mids = test["match_id"].unique()
    yb = (test["won"] >= 0.5).astype(float).to_numpy()
    d = (test["p_engine"].to_numpy() - yb) ** 2 - (test["p_logistic"].to_numpy() - yb) ** 2
    by = pd.Series(d).groupby(test["match_id"].to_numpy()).agg(["sum", "size"])
    boots = []
    for _ in range(2000):
        pick = by.iloc[rng.integers(0, len(by), len(by))]
        boots.append(pick["sum"].sum() / pick["size"].sum())
    print(f"\nBrier difference engine - logistic: {d.mean():+.4f} "
          f"(95% CI {np.percentile(boots, 2.5):+.4f} to {np.percentile(boots, 97.5):+.4f}, match bootstrap)")

    print("\nCalibration (all states): predicted chase-success bucket vs actual")
    bins = [0, .1, .25, .4, .6, .75, .9, 1.0001]
    cal = []
    for col in ("p_engine", "p_logistic"):
        b = pd.cut(test[col], bins, right=False)
        t = test.groupby(b, observed=True).agg(n=("won", "size"), predicted=(col, "mean"), actual=("won", "mean"))
        t.insert(0, "model", col.replace("p_", ""))
        cal.append(t)
    print(pd.concat(cal).to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
