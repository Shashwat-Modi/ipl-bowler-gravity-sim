"""Step 1: Rajasthan Royals 2026 bowling roster and phase audit.

Everything comes from data/processed_deliveries.csv.
- 2026 overs: legal balls bowled for RR in 2026 / 6.
- Phase splits use the full dataset (2023-2026, all teams the bowler played for):
  Powerplay overs 1-6, Middle 7-15, Death 16-20 (the CSV's 'over' is 0-based).
- Economy excludes byes and leg-byes (standard bowling figures).
- Wicket rate = bowler-credited wickets per 100 legal balls.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rr_roster import core_bowlers, middle_share, roles

CSV_PATH = Path("data") / "processed_deliveries.csv"
TEAM = "Rajasthan Royals"
SEASON = 2026
# The core attack is now derived from the data (top 5 by 2026 RR overs, rr_roster.py).
# The originally proposed core is kept here for comparison.
ORIGINAL_CORE = ["JC Archer", "RA Jadeja", "Ravi Bishnoi", "Sandeep Sharma", "N Burger"]
CORE = core_bowlers()
ALTERNATES = [b for b in ORIGINAL_CORE + ["TU Deshpande"] if b not in CORE]
PHASES = {"PP": (0, 5), "Mid": (6, 14), "Death": (15, 19)}


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, dtype={"match_id": str}, parse_dates=["date"])
    extras = df["extras_type"].fillna("")
    df["is_legal"] = ~extras.str.contains("wides|noballs")
    byes_only = extras.isin(["byes", "legbyes"])
    with_noball = extras.str.contains("noballs") & extras.str.contains("byes")
    df["conceded"] = np.select([byes_only, with_noball],
                               [df["batsman_runs"], df["batsman_runs"] + 1], default=df["total_runs"])
    df["phase"] = pd.cut(df["over"], bins=[-1, 5, 14, 19], labels=list(PHASES))
    return df


def phase_table(df: pd.DataFrame, bowlers: list[str]) -> pd.DataFrame:
    sub = df[df["bowler"].isin(bowlers)]
    g = sub.groupby(["bowler", "phase"], observed=False).agg(
        balls=("is_legal", "sum"), runs=("conceded", "sum"), wkts=("is_bowler_wicket", "sum"))
    g["econ"] = (6 * g["runs"] / g["balls"]).where(g["balls"] > 0)
    g["wkt%"] = (100 * g["wkts"] / g["balls"]).where(g["balls"] > 0)
    wide = g[["balls", "econ", "wkt%"]].unstack("phase")
    wide.columns = [f"{p}_{m}" for m, p in wide.columns]
    order = [f"{p}_{m}" for p in PHASES for m in ("balls", "econ", "wkt%")]
    return wide[order]


def main() -> None:
    df = load()
    rr = df[(df["season"] == SEASON) & (df["bowling_team"] == TEAM)]
    print(f"RR 2026: {rr['match_id'].nunique()} matches in the data\n")

    overs_2026 = (rr[rr["is_legal"]].groupby("bowler").size() / 6).sort_values(ascending=False)
    totals = df.groupby("bowler").agg(balls=("is_legal", "sum"), runs=("conceded", "sum"),
                                      wkts=("is_bowler_wicket", "sum"))
    summary = pd.DataFrame({
        "overs_2026_RR": overs_2026,
        "balls_2023_26": totals["balls"],
        "economy": 6 * totals["runs"] / totals["balls"],
        "wkt%": 100 * totals["wkts"] / totals["balls"],
    }).loc[overs_2026.index]

    print("=" * 100)
    print("All RR bowlers in 2026, sorted by overs bowled for RR (career columns use 2023-2026, all teams)")
    print("=" * 100)
    print(summary.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\nPhase splits, 2023-2026 (econ = runs per over, wkt% = wickets per 100 legal balls)")
    print(phase_table(df, list(overs_2026.index)).to_string(float_format=lambda x: f"{x:.2f}"))

    print("\nCore check:")
    for name in CORE + ALTERNATES:
        overs = overs_2026.get(name, 0.0)
        status = "bowled for RR in 2026" if overs > 0 else "NOT in RR's 2026 bowling data"
        print(f"  {name:<16} {overs:5.1f} overs  {status}")
    print(f"\nCore attack used by the optimizer (top 5 by 2026 RR overs): {CORE}")
    share, role = middle_share(CORE), roles(CORE)
    print("Roles from usage (share of 2023-2026 balls in overs 7-15):")
    for b in CORE:
        print(f"  {b:<16} {100 * share[b]:5.1f}% middle overs -> {role[b]}")


if __name__ == "__main__":
    main()
