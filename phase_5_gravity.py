"""Phase 5: True Gravity — extra wickets a bowler's dot-ball pressure creates
for the bowler at the other end.

Method
1. Out-of-season predictions for all four seasons (2023-2026). Each season is
   scored by a model trained only on the other three, so no ball is scored by
   a model that saw it in training.
2. Pressure balls only: rolling_12_ball_dot_pct > 40% (5+ dots in the last 12
   legal balls).
3. Gravity Lift = P(wicket | actual dot pct) - P(wicket | league-average dot pct).
4. Credit goes to the pressure builders at the other end: every bowler in the
   12-ball window *other than the current bowler*, in proportion to the
   window's dots they bowled. The current bowler's own dots are his own
   pressure, not gravity.
5. Leaderboard ranks positive lift (negative lift clipped to 0) per 100 overs
   bowled, minimum MIN_OVERS overs. net_per_100 keeps negative lift too, as a
   check; a 90% interval from resampling matches shows how noisy each rank is.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from train_model import FEATURES, fit, prepare

DATA_PATH = Path("data") / "features_with_players.parquet"
OUTPUT_PATH = Path("data") / "gravity_credits.parquet"
WINDOW = 12
PRESSURE_PCT = 40.0
MIN_OVERS = 60
TOP_N = 15
N_BOOT = 500
SPOTLIGHT = ["Sandeep Sharma", "JJ Bumrah"]


def wicket_index(model) -> int:
    return list(model.classes_).index("wicket")


def out_of_season_lift(df: pd.DataFrame, baseline_pct: float) -> pd.DataFrame:
    """Actual vs baseline wicket probability on pressure balls, each season
    scored by a model trained on the other seasons."""
    seasons = sorted(df["season"].dropna().unique())
    parts = []
    for s in seasons:
        others = [x for x in seasons if x != s]
        valid_season = max(others)  # used only to pick the number of trees
        model = fit(df[df["season"].isin(others) & (df["season"] != valid_season)],
                    df[df["season"] == valid_season], FEATURES)
        w = wicket_index(model)

        balls = df[(df["season"] == s) & (df["rolling_12_ball_dot_pct"] > PRESSURE_PCT)]
        X = balls[FEATURES]
        actual = model.predict_proba(X)[:, w]
        baseline = model.predict_proba(X.assign(rolling_12_ball_dot_pct=baseline_pct))[:, w]
        parts.append(pd.DataFrame({"actual_prob": actual, "baseline_prob": baseline}, index=balls.index))
        print(f"  {s}: model trained on {others} ({model.n_estimators} trees), "
              f"{len(balls):,} pressure balls scored")
    return pd.concat(parts)


def pressure_credits(df: pd.DataFrame, lift: pd.DataFrame) -> pd.DataFrame:
    """One row per (pressure ball, other-end bowler) with that bowler's dot share."""
    rows = []
    pressure_idx = set(lift.index)
    for _, inn in df.groupby(["match_id", "innings"], sort=False):
        legal = inn[inn["is_legal_ball"]]
        bowlers = legal["bowler"].to_numpy()
        dots = legal["is_dot"].to_numpy()
        for idx, k, current in zip(inn.index, inn["legal_balls_before"], inn["bowler"]):
            if idx not in pressure_idx:
                continue
            w_bowlers, w_dots = bowlers[k - WINDOW:k], dots[k - WINDOW:k]
            total = w_dots.sum()
            for b in set(w_bowlers[w_dots]) - {current}:
                rows.append((idx, b, (w_dots & (w_bowlers == b)).sum() / total))
    credits = pd.DataFrame(rows, columns=["ball", "credited_bowler", "dot_share"]).set_index("ball")
    credits = credits.join(lift)
    credits["lift"] = credits["actual_prob"] - credits["baseline_prob"]
    credits["positive_credit"] = credits["lift"].clip(lower=0) * credits["dot_share"]
    credits["net_credit"] = credits["lift"] * credits["dot_share"]
    credits["match_id"] = df.loc[credits.index, "match_id"].to_numpy()
    return credits


def bootstrap_interval(credits: pd.DataFrame, df: pd.DataFrame, bowlers: list[str]) -> pd.DataFrame:
    """90% interval for gravity per 100 overs, resampling whole matches."""
    matches = df["match_id"].unique()
    credit = (credits[credits["credited_bowler"].isin(bowlers)]
              .pivot_table(index="match_id", columns="credited_bowler", values="positive_credit", aggfunc="sum")
              .reindex(index=matches, columns=bowlers).fillna(0).to_numpy())
    balls = (df[df["bowler"].isin(bowlers)]
             .pivot_table(index="match_id", columns="bowler", values="is_legal_ball", aggfunc="sum")
             .reindex(index=matches, columns=bowlers).fillna(0).to_numpy())

    rng = np.random.default_rng(42)
    samples = np.empty((N_BOOT, len(bowlers)))
    for i in range(N_BOOT):
        pick = rng.integers(0, len(matches), len(matches))
        overs = balls[pick].sum(axis=0) / 6
        samples[i] = 100 * credit[pick].sum(axis=0) / np.where(overs > 0, overs, np.nan)
    lo, hi = np.nanpercentile(samples, [5, 95], axis=0)
    return pd.DataFrame({"ci_low": lo, "ci_high": hi}, index=bowlers)


def main() -> None:
    df = prepare(pd.read_parquet(DATA_PATH))
    baseline_pct = df["rolling_12_ball_dot_pct"].mean()

    print("=" * 100)
    print("PHASE 5: True Gravity Leaderboard (2023-2026, out-of-season predictions)")
    print("=" * 100)
    print(f"League-average rolling_12_ball_dot_pct (baseline): {baseline_pct:.1f}%")
    print(f"Pressure balls: dot pct > {PRESSURE_PCT:.0f}%\n")

    lift = out_of_season_lift(df, baseline_pct)
    credits = pressure_credits(df, lift)
    credits.to_parquet(OUTPUT_PATH)

    l = lift["actual_prob"] - lift["baseline_prob"]
    print(f"\nOn pressure balls: avg wicket prob {100 * lift['actual_prob'].mean():.2f}% vs "
          f"{100 * lift['baseline_prob'].mean():.2f}% at league-average dots "
          f"({100 * (l > 0).mean():.0f}% of balls show positive lift)\n")

    # Per-bowler totals across all four seasons.
    legal = df[df["is_legal_ball"]]
    stats = pd.DataFrame({
        "overs": legal.groupby("bowler").size() / 6,
        "economy": 6 * df.groupby("bowler")["bowler_conceded"].sum() / legal.groupby("bowler").size(),
        "dot_pct": 100 * legal.groupby("bowler")["is_dot"].mean(),
    })
    by_bowler = credits.groupby("credited_bowler").agg(
        positive_lift=("positive_credit", "sum"), net_lift=("net_credit", "sum"),
        pressure_balls=("dot_share", "size"))
    board = stats.join(by_bowler, how="left").fillna({"positive_lift": 0, "net_lift": 0, "pressure_balls": 0})
    board["gravity_per_100"] = 100 * board["positive_lift"] / board["overs"]
    board["net_per_100"] = 100 * board["net_lift"] / board["overs"]

    qualified = board[board["overs"] >= MIN_OVERS].sort_values("gravity_per_100", ascending=False)
    qualified["rank"] = range(1, len(qualified) + 1)
    qualified["net_rank"] = qualified["net_per_100"].rank(ascending=False).astype(int)

    show = list(qualified.index[:TOP_N]) + [b for b in SPOTLIGHT if b in qualified.index[TOP_N:]]
    qualified = qualified.join(bootstrap_interval(credits, df, show))

    cols = ["rank", "overs", "economy", "dot_pct", "pressure_balls",
            "gravity_per_100", "ci_low", "ci_high", "net_per_100", "net_rank"]
    fmt = lambda x: f"{x:.2f}"  # noqa: E731
    print(f"Top {TOP_N} Gravity Leaderboard (min {MIN_OVERS} overs, {len(qualified)} bowlers qualify)")
    print(qualified[cols].head(TOP_N).to_string(float_format=fmt))

    print("\nSpotlight:")
    spot = qualified.reindex(SPOTLIGHT)
    print(spot[cols].to_string(float_format=fmt))
    for b in SPOTLIGHT:
        if b not in qualified.index:
            print(f"  {b}: under {MIN_OVERS} overs or no data")

    print("\ngravity_per_100 = extra wickets at the other end per 100 overs bowled (positive lift only).")
    print("ci_low/ci_high = 90% range from resampling matches. net_per_100 also subtracts negative lift.")
    print(f"pressure_balls = pressure balls where this bowler had dots in the window. Credits saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
