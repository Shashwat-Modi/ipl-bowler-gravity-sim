"""Venue-adjusted, shrunk player stats, using only matches before each match.

For each match (on its date), using matches from strictly earlier dates:

1) venue_multiplier = venue run rate / league run rate.
   The venue's run rate is itself shrunk toward the league rate (VENUE_PRIOR_BALLS),
   so a ground with one or two matches isn't treated as extreme. A venue with
   no history gets 1.0.

2) Bowlers
   - Runs conceded excludes byes and leg-byes (standard bowling figures).
   - Each past match's runs are divided by *that* match's venue_multiplier
     before being added up, so 30 runs at a flat ground count for less.
   - bowler_adjusted_economy: adjusted runs per 6 legal balls.
   - bowler_wicket_rate: bowler-credited wickets per legal ball.

3) Strikers
   - striker_adjusted_strike_rate: venue-adjusted runs per 100 balls faced
     (wides aren't balls faced).

4) Bayesian shrinkage with a 120-ball prior:
       shrunk = (player_total + 120 * league_rate) / (player_balls + 120)
   A player with 120 prior balls is pulled halfway to the league average;
   a debutant gets the league average.

The very first match date has no history, so the league-level stats (and
everything built on them) are empty there; LightGBM handles missing values.
"""

from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("data") / "features.parquet"
OUTPUT_PATH = Path("data") / "features_with_players.parquet"

SHRINK_BALLS = 120
VENUE_PRIOR_BALLS = 720  # about three innings
SUMMARY_PLAYERS = ["Bumrah", "Sandeep Sharma"]


def prior_totals(per_date: pd.DataFrame, key: str | None, cols: list[str]) -> pd.DataFrame:
    """Running totals from strictly earlier dates (excludes the current date)."""
    sort_keys = ([key] if key else []) + ["date"]
    per_date = per_date.sort_values(sort_keys).copy()
    grouped = per_date.groupby(key)[cols] if key else per_date[cols]
    prior = grouped.cumsum() - per_date[cols]
    out = per_date[sort_keys].copy()
    out[[f"prior_{c}" for c in cols]] = prior.to_numpy()
    return out


def add_ball_helpers(df: pd.DataFrame) -> pd.DataFrame:
    extras = df["extras_type"].fillna("")
    byes_only = extras.isin(["byes", "legbyes"])
    with_noball = extras.str.contains("noballs") & extras.str.contains("byes")
    # Byes/leg-byes aren't charged to the bowler; a no-ball's 1-run penalty is.
    df["bowler_conceded"] = np.select(
        [byes_only, with_noball],
        [df["batsman_runs"], df["batsman_runs"] + 1],
        default=df["total_runs"],
    )
    df["is_ball_faced"] = ~extras.str.contains("wides")
    return df


def league_rates(df: pd.DataFrame) -> pd.DataFrame:
    """League-wide rates per ball from strictly earlier dates."""
    per_date = df.groupby("date").agg(
        runs=("total_runs", "sum"),
        legal=("is_legal_ball", "sum"),
        conceded=("bowler_conceded", "sum"),
        bowler_wkts=("is_bowler_wicket", "sum"),
        bat_runs=("batsman_runs", "sum"),
        faced=("is_ball_faced", "sum"),
    ).reset_index()
    p = prior_totals(per_date, None, ["runs", "legal", "conceded", "bowler_wkts", "bat_runs", "faced"])
    legal = p["prior_legal"].replace(0, np.nan)
    return pd.DataFrame({
        "date": p["date"],
        "league_rr_per_ball": p["prior_runs"] / legal,
        "league_conceded_per_ball": p["prior_conceded"] / legal,
        "league_wkt_per_ball": p["prior_bowler_wkts"] / legal,
        "league_runs_per_faced": p["prior_bat_runs"] / p["prior_faced"].replace(0, np.nan),
    })


def venue_multipliers(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    per_match = df.groupby(["match_id", "venue", "date"], dropna=False).agg(
        runs=("total_runs", "sum"), legal=("is_legal_ball", "sum")).reset_index()
    per_date = per_match.groupby(["venue", "date"], dropna=False)[["runs", "legal"]].sum().reset_index()
    p = prior_totals(per_date, "venue", ["runs", "legal"]).merge(league, on="date")

    league_rr = p["league_rr_per_ball"]
    venue_rr = (p["prior_runs"] + VENUE_PRIOR_BALLS * league_rr) / (p["prior_legal"] + VENUE_PRIOR_BALLS)
    p["venue_multiplier"] = (venue_rr / league_rr).fillna(1.0)

    return per_match[["match_id", "venue", "date"]].merge(
        p[["venue", "date", "venue_multiplier"]], on=["venue", "date"], how="left")[["match_id", "venue_multiplier"]]


def shrink(total, balls, league_rate):
    return (total + SHRINK_BALLS * league_rate) / (balls + SHRINK_BALLS)


def bowler_stats(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    per_match = df.groupby(["bowler", "match_id", "date"]).agg(
        conceded=("bowler_conceded", "sum"),
        legal=("is_legal_ball", "sum"),
        wkts=("is_bowler_wicket", "sum"),
        venue_multiplier=("venue_multiplier", "first"),
    ).reset_index()
    per_match["adj_conceded"] = per_match["conceded"] / per_match["venue_multiplier"]

    per_date = per_match.groupby(["bowler", "date"])[["conceded", "adj_conceded", "legal", "wkts"]].sum().reset_index()
    p = prior_totals(per_date, "bowler", ["conceded", "adj_conceded", "legal", "wkts"]).merge(league, on="date")

    balls = p["prior_legal"]
    out = p[["bowler", "date"]].copy()
    out["bowler_prior_balls"] = balls.astype(int)
    out["bowler_raw_economy"] = (6 * p["prior_conceded"] / balls).where(balls > 0)
    out["bowler_adjusted_economy"] = 6 * shrink(p["prior_adj_conceded"], balls, p["league_conceded_per_ball"])
    out["bowler_wicket_rate"] = shrink(p["prior_wkts"], balls, p["league_wkt_per_ball"])
    return out


def striker_stats(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    per_match = df.groupby(["batter", "match_id", "date"]).agg(
        runs=("batsman_runs", "sum"),
        faced=("is_ball_faced", "sum"),
        venue_multiplier=("venue_multiplier", "first"),
    ).reset_index()
    per_match["adj_runs"] = per_match["runs"] / per_match["venue_multiplier"]

    per_date = per_match.groupby(["batter", "date"])[["runs", "adj_runs", "faced"]].sum().reset_index()
    p = prior_totals(per_date, "batter", ["runs", "adj_runs", "faced"]).merge(league, on="date")

    balls = p["prior_faced"]
    out = p[["batter", "date"]].copy()
    out["striker_prior_balls"] = balls.astype(int)
    out["striker_adjusted_strike_rate"] = 100 * shrink(p["prior_adj_runs"], balls, p["league_runs_per_faced"])
    return out


def print_summary(df: pd.DataFrame) -> None:
    print("=" * 92)
    print("Bowler comparison going into each player's final match in the dataset")
    print("(all stats use only matches before that one)")
    print("=" * 92)
    rows = []
    for pattern in SUMMARY_PLAYERS:
        names = df.loc[df["bowler"].str.contains(pattern, na=False), "bowler"].unique()
        if len(names) == 0:
            print(f"  No bowler matching '{pattern}' found")
            continue
        name = names[0]
        last = df[df["bowler"] == name].sort_values("date").iloc[-1]
        rows.append({
            "bowler": name,
            "final_match": f"{last['match_id']} ({last['date']:%Y-%m-%d})",
            "prior_balls": last["bowler_prior_balls"],
            "raw_economy": last["bowler_raw_economy"],
            "adjusted_economy": last["bowler_adjusted_economy"],
            "balls_per_wkt": 1 / last["bowler_wicket_rate"],
            "league_economy": 6 * last["league_conceded_per_ball"],
        })
    if rows:
        print(pd.DataFrame(rows).set_index("bowler").to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nadjusted_economy = venue-adjusted runs per over, shrunk toward the league economy (120-ball prior).")
    print("balls_per_wkt comes from the shrunk wicket rate; lower is better for both.")


def main() -> None:
    df = add_ball_helpers(pd.read_parquet(INPUT_PATH))
    league = league_rates(df)

    df = df.merge(venue_multipliers(df, league), on="match_id", how="left")
    df = df.merge(league, on="date", how="left")
    df = df.merge(bowler_stats(df, league), on=["bowler", "date"], how="left")
    df = df.merge(striker_stats(df, league), on=["batter", "date"], how="left")
    df = df.sort_values(["match_id", "innings", "over", "delivery"], kind="stable").reset_index(drop=True)

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {OUTPUT_PATH}")
    vm = df.drop_duplicates("match_id")["venue_multiplier"]
    print(f"venue_multiplier range: {vm.min():.3f} to {vm.max():.3f}\n")

    print_summary(df)


if __name__ == "__main__":
    main()
