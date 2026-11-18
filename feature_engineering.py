"""Phase 3: per-ball match-state and pressure features.

Every feature describes the situation *before* the ball is bowled, using only
earlier balls, so a model can't peek at the outcome it's predicting.

New columns
- is_legal_ball, is_dot: helpers (a dot is a legal ball with no runs at all).
- legal_balls_before, runs_before: innings progress before this ball.
- current_run_rate: runs per over so far (both innings).
- balls_remaining, required_run_rate: chase only (innings 2), using the
  target's overs so rain-shortened chases work.
- rolling_12_ball_dot_pct: % dots in the previous 12 legal balls of this
  innings. Empty until 12 legal balls have been bowled.
- striker_balls_faced: balls the striker had faced before this one (wides
  don't count as faced; no-balls do).
- is_new_batter: striker_balls_faced < 6.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

# CSV + pickle instead of Parquet: Windows Smart App Control blocks pyarrow here.
INPUT_PATH = Path("data") / "processed_deliveries.csv"
OUTPUT_PATH = Path("data") / "features.pkl"

WINDOW = 12
NEW_BATTER_BALLS = 6
INNINGS_KEYS = ["match_id", "innings"]


def add_innings_progress(df: pd.DataFrame) -> pd.DataFrame:
    extras = df["extras_type"].fillna("")
    df["is_legal_ball"] = ~extras.str.contains("wides|noballs")
    df["is_dot"] = df["is_legal_ball"] & (df["total_runs"] == 0)

    g = df.groupby(INNINGS_KEYS)
    # Cumulative totals *before* this ball.
    df["legal_balls_before"] = g["is_legal_ball"].cumsum() - df["is_legal_ball"]
    df["runs_before"] = g["total_runs"].cumsum() - df["total_runs"]

    overs_done = df["legal_balls_before"] / 6
    df["current_run_rate"] = (df["runs_before"] / (overs_done + SM_EPS)).where(overs_done > 0)

    df["balls_remaining"] = (df["target_overs"] * 6 - df["legal_balls_before"]).astype("Int64")
    runs_needed = df["target"] - df["runs_before"]
    valid = df["balls_remaining"].gt(0).fillna(False)
    df["required_run_rate"] = (runs_needed / (df["balls_remaining"] / 6 + SM_EPS)).where(valid).astype("float64")
    return df


def add_rolling_dot_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Dots in the previous 12 legal balls.

    Build a lookup of "cumulative dots after k legal balls" per innings, then
    for each ball take cum[k] - cum[k - 12], where k = legal_balls_before.
    A wide or no-ball gets the same window as the legal ball that follows it.
    """
    legal = df[df["is_legal_ball"]]
    lookup = legal[INNINGS_KEYS].copy()
    lookup["k"] = legal.groupby(INNINGS_KEYS).cumcount() + 1
    lookup["cum_dots"] = legal.groupby(INNINGS_KEYS)["is_dot"].cumsum()
    # k = 0: no balls bowled yet, no dots.
    starts = df[INNINGS_KEYS].drop_duplicates().assign(k=0, cum_dots=0)
    lookup = pd.concat([starts, lookup], ignore_index=True)

    now = df[INNINGS_KEYS].assign(k=df["legal_balls_before"])
    then = df[INNINGS_KEYS].assign(k=df["legal_balls_before"] - WINDOW)
    cum_now = now.merge(lookup, on=INNINGS_KEYS + ["k"], how="left")["cum_dots"].to_numpy()
    cum_then = then.merge(lookup, on=INNINGS_KEYS + ["k"], how="left")["cum_dots"].to_numpy()

    # cum_then is missing until 12 legal balls exist, so the result is NaN then.
    df["rolling_12_ball_dot_pct"] = 100 * (cum_now - cum_then) / WINDOW
    return df


def add_striker_features(df: pd.DataFrame) -> pd.DataFrame:
    faced = (~df["extras_type"].fillna("").str.contains("wides")).astype(int)
    by_batter = df.assign(_faced=faced).groupby(INNINGS_KEYS + ["batter"])["_faced"]
    df["striker_balls_faced"] = by_batter.cumsum() - faced
    df["is_new_batter"] = df["striker_balls_faced"] < NEW_BATTER_BALLS
    return df


def print_pressure_table(df: pd.DataFrame) -> None:
    chase = df[(df["innings"] == 2)
               & df["rolling_12_ball_dot_pct"].notna()
               & df["required_run_rate"].notna()].copy()

    # Expected wickets from over number alone, to separate pressure from
    # "it's the death overs, wickets fall anyway".
    rate_by_over = chase.groupby("over")["is_wicket"].sum() / (chase.groupby("over")["is_legal_ball"].sum() + SM_EPS)
    chase["expected_wkt"] = chase["is_legal_ball"] * chase["over"].map(rate_by_over)

    chase["dot_pressure"] = np.where(chase["rolling_12_ball_dot_pct"] > 40, "dots > 40%", "dots <= 40%")
    chase["rrr_pressure"] = np.where(chase["required_run_rate"] > 10, "RRR > 10", "RRR <= 10")

    g = chase.groupby(["rrr_pressure", "dot_pressure"]).agg(
        legal_balls=("is_legal_ball", "sum"),
        wickets=("is_wicket", "sum"),
        bowler_wickets=("is_bowler_wicket", "sum"),
        expected=("expected_wkt", "sum"),
    )
    table = pd.DataFrame({
        "legal_balls": g["legal_balls"],
        "wickets": g["wickets"],
        "wkt_per_100": 100 * g["wickets"] / (g["legal_balls"] + SM_EPS),
        "bowler_wkt_per_100": 100 * g["bowler_wickets"] / (g["legal_balls"] + SM_EPS),
        "expected_per_100": 100 * g["expected"] / (g["legal_balls"] + SM_EPS),
        "obs_vs_expected": g["wickets"] / (g["expected"] + SM_EPS),
    })

    base = table.loc[("RRR <= 10", "dots <= 40%"), "wkt_per_100"]
    table["lift_vs_calm"] = table["wkt_per_100"] / (base + SM_EPS)

    print("=" * 96)
    print("Chase wicket rate by pressure (innings 2, from the 13th legal ball on)")
    print("=" * 96)
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nwkt_per_100 = wickets per 100 legal balls; expected_per_100 = rate expected from over number alone;")
    print("lift_vs_calm = wicket rate relative to the low-pressure cell (RRR <= 10, dots <= 40%).")


def load_deliveries(path: Path) -> pd.DataFrame:
    """Read the CSV and restore the types the parser produced."""
    df = pd.read_csv(path, dtype={"match_id": str}, parse_dates=["date"])
    for col in ("season", "target", "target_overs"):
        df[col] = df[col].astype("Int64")
    return df


def main() -> None:
    df = load_deliveries(INPUT_PATH)
    # Parser output is already in ball order; sort defensively.
    df = df.sort_values(["match_id", "innings", "over", "delivery"], kind="stable").reset_index(drop=True)

    df = add_innings_progress(df)
    df = add_rolling_dot_pct(df)
    df = add_striker_features(df)

    df.to_pickle(OUTPUT_PATH)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {OUTPUT_PATH}\n")

    print_pressure_table(df)


if __name__ == "__main__":
    main()
