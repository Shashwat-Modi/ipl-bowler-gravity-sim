"""Phase 2: a quick test of "gravity" with plain group-bys, no model.

Question: if the partner bowled 4+ dot balls in over N-1, is the wicket rate
in over N higher?

Definitions
- Dot ball: a legal delivery (not a wide or no-ball) with no runs at all.
- Wicket rate: wickets per 100 legal balls in over N. All wickets, plus
  bowler-credited wickets (no run-outs or retirements) shown alongside.
- Pressure over: over N-1 had 4 or more dot balls.

Why the extra tables
Dots and wickets both change a lot by phase (powerplay overs have more dots;
death overs have more wickets). A raw comparison can mislead, so we also
compare each group with the rate *expected* from its mix of over numbers, and
split by phase and by whether over N-1 already took a wicket (a new batter is
easier to dismiss whatever the pressure).
"""

import math
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data") / "processed_deliveries.parquet"
PRESSURE_DOTS = 4


def build_over_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per over, with that over's stats and the previous over's."""
    df = df.copy()
    df["is_legal"] = ~df["extras_type"].fillna("").str.contains("wides|noballs")
    df["is_dot"] = df["is_legal"] & (df["total_runs"] == 0)

    keys = ["match_id", "innings", "over"]
    overs = df.groupby(keys).agg(
        bowler=("bowler", "first"),
        legal_balls=("is_legal", "sum"),
        dots=("is_dot", "sum"),
        wickets=("is_wicket", "sum"),
        bowler_wickets=("is_bowler_wicket", "sum"),
    ).reset_index()

    # Pull the previous over's stats onto each over (same innings only).
    prev = overs[keys + ["bowler", "dots", "wickets"]].copy()
    prev["over"] += 1
    prev = prev.rename(columns={"bowler": "prev_bowler", "dots": "prev_dots",
                                "wickets": "prev_wickets"})
    overs = overs.merge(prev, on=keys, how="inner")

    # Over N-1 should always be the partner; drop any data glitches.
    overs = overs[overs["bowler"] != overs["prev_bowler"]]

    overs["pressure"] = overs["prev_dots"] >= PRESSURE_DOTS
    overs["phase"] = pd.cut(overs["over"], bins=[-1, 5, 14, 19],
                            labels=["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"])
    return overs


def add_expected(overs: pd.DataFrame) -> pd.DataFrame:
    """Expected wickets for each over = its legal balls x the league rate for
    that innings and over number. Removes the effect of when overs happen."""
    rates = overs.groupby(["innings", "over"]).agg(w=("wickets", "sum"), b=("legal_balls", "sum"))
    rates["rate"] = rates["w"] / rates["b"]
    overs = overs.merge(rates["rate"], left_on=["innings", "over"], right_index=True)
    overs["expected_wickets"] = overs["legal_balls"] * overs["rate"]
    return overs


def summarise(overs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = overs.groupby(by, observed=True).agg(
        overs=("wickets", "size"),
        balls=("legal_balls", "sum"),
        wkts=("wickets", "sum"),
        bowler_wkts=("bowler_wickets", "sum"),
        expected=("expected_wickets", "sum"),
        overs_with_wkt=("wickets", lambda s: (s > 0).sum()),
    )
    out = pd.DataFrame({
        "overs": g["overs"],
        "wkts": g["wkts"],
        "wkt_per_100": 100 * g["wkts"] / g["balls"],
        "bowler_wkt_per_100": 100 * g["bowler_wkts"] / g["balls"],
        "pct_overs_with_wkt": 100 * g["overs_with_wkt"] / g["overs"],
        "expected_per_100": 100 * g["expected"] / g["balls"],
        "obs_vs_expected": g["wkts"] / g["expected"],
    })
    return out


def two_proportion_p(w1, n1, w2, n2) -> float:
    """Two-sided p-value for a difference in per-ball wicket rates.
    Treats balls as independent, which is only roughly true."""
    p = (w1 + w2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (w1 / n1 - w2 / n2) / se
    return math.erfc(abs(z) / math.sqrt(2))


def fmt(table: pd.DataFrame) -> str:
    return table.to_string(float_format=lambda x: f"{x:.2f}")


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    overs = add_expected(build_over_table(df))
    label = {False: f"0-{PRESSURE_DOTS - 1} dots", True: f"{PRESSURE_DOTS}+ dots"}
    overs["prev_over"] = overs["pressure"].map(label)

    print("=" * 78)
    print("PHASE 2: Does partner pressure in over N-1 raise the wicket rate in over N?")
    print("=" * 78)
    print(f"{len(overs):,} overs analysed (first over of each innings has no previous over)\n")

    # 1. Headline
    head = summarise(overs, ["prev_over"])
    print("1. Headline: wicket rate in over N by dots in over N-1")
    print(fmt(head), "\n")

    hi = overs[overs["pressure"]]
    lo = overs[~overs["pressure"]]
    lift = (hi["wickets"].sum() / hi["legal_balls"].sum()) / (lo["wickets"].sum() / lo["legal_balls"].sum())
    p = two_proportion_p(hi["wickets"].sum(), hi["legal_balls"].sum(),
                         lo["wickets"].sum(), lo["legal_balls"].sum())
    print(f"   Raw lift: {lift:.2f}x  (p = {p:.4f})")
    print(f"   Observed vs expected (given over number): "
          f"{head.loc[label[True], 'obs_vs_expected']:.2f} for pressure overs, "
          f"{head.loc[label[False], 'obs_vs_expected']:.2f} for the rest\n")

    # 2. Dose response
    print("2. Dose response: wicket rate in over N by exact dot count in over N-1")
    print(fmt(summarise(overs, ["prev_dots"])), "\n")

    # 3. By phase
    print("3. By phase (does the effect hold within each part of the innings?)")
    print(fmt(summarise(overs, ["phase", "prev_over"])), "\n")

    # 4. Control for a wicket already falling in over N-1
    overs["prev_had_wkt"] = overs["prev_wickets"].gt(0).map({True: "wicket in N-1", False: "no wicket in N-1"})
    print("4. Split by whether over N-1 took a wicket (new-batter effect)")
    print(fmt(summarise(overs, ["prev_had_wkt", "prev_over"])), "\n")

    # 5. By innings
    print("5. By innings (setting a total vs chasing)")
    print(fmt(summarise(overs, ["innings", "prev_over"])), "\n")

    print("Columns: wkt_per_100 = wickets per 100 legal balls in over N; "
          "expected_per_100 = rate expected from the over numbers alone;\n"
          "obs_vs_expected > 1 means more wickets than the timing of the overs explains.")


if __name__ == "__main__":
    main()
