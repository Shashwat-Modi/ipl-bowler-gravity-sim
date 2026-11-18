"""Venue-adjusted, shrunk player stats, using only matches before each match.

For each match (on its date), using matches from strictly earlier dates:

1) venue_multiplier = venue run rate / league run rate.
   The venue's run rate is shrunk toward the league rate (VENUE_PRIOR_BALLS),
   so a ground with one or two matches isn't treated as extreme. A venue with
   no history gets 1.0.

2) Bowlers, overall
   - Runs conceded excludes byes and leg-byes (standard bowling figures).
   - Each past match's runs are divided by *that* match's venue_multiplier.
   - bowler_adjusted_economy / bowler_wicket_rate, shrunk toward the league
     average with a 120-ball prior.

3) Bowlers, by phase of the current ball (PP overs 1-6, Mid 7-15, Death 16-20)
   - bowler_phase_adj_economy / bowler_phase_wicket_rate, same venue
     adjustment, shrunk with a 60-ball prior.
   - Selection bias: captains keep bowlers out of phases where they're poor
     matchups, so little history in a phase is itself a warning sign. A bowler
     with fewer than 60 prior balls in the phase is shrunk toward that phase's
     75th-percentile economy (more expensive than average) and 25th-percentile
     wicket rate, not toward the league average. Percentiles are across
     bowlers with 60+ prior balls in the phase.
   - Out-of-role phases get a stronger prior. role_ratio = the bowler's share
     of his prior balls bowled in this phase / the league's share of balls in
     this phase (1.0 = used there as often as a typical bowler). Below 1.0:
       prior weight = 60 balls / role_ratio^2 (half the normal usage -> 240
       balls; floor 0.2 -> at most 1,500 balls), and
       prior target moves from the league phase average toward the 75th-pct
       economy / 25th-pct wicket rate in proportion to (1 - role_ratio).
     So a middle-overs spinner's few death overs (picked by the captain when
     conditions suit) can't outrank an established death bowler on a small,
     selection-biased sample.

4) Strikers
   - striker_adjusted_strike_rate: venue-adjusted runs per 100 balls faced,
     shrunk with a 120-ball prior.

The very first match date has no history, so league-level stats (and
everything built on them) are empty there; LightGBM handles missing values.

Also saves data/player_snapshot.pkl: every stat computed from *all* matches,
i.e. each player's current form going into the next season. The optimizer
and sanity checks use it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

INPUT_PATH = Path("data") / "features.pkl"
OUTPUT_PARQUET = Path("data") / "features_with_players.parquet"
OUTPUT_PICKLE = Path("data") / "features_with_players.pkl"
SNAPSHOT_PATH = Path("data") / "player_snapshot.pkl"

SHRINK_BALLS = 120
PHASE_SHRINK_BALLS = 60
PHASE_MIN_BALLS = 60
ROLE_RATIO_FLOOR = 0.2
VENUE_PRIOR_BALLS = 720  # about three innings
SUMMARY_PLAYERS = ["Bumrah", "Sandeep Sharma"]

PHASE_BINS = [-1, 5, 14, 19]  # 0-based over numbers
PHASES = ["PP", "Mid", "Death"]


def phase_of_over(over):
    """0-based over number -> phase label."""
    return pd.cut(pd.Series(over), bins=PHASE_BINS, labels=PHASES).astype(str).to_numpy()


def prior_totals(per_date: pd.DataFrame, key, cols: list[str]) -> pd.DataFrame:
    """Running totals from strictly earlier dates (excludes the current date)."""
    keys = [key] if isinstance(key, str) else list(key or [])
    sort_keys = keys + ["date"]
    per_date = per_date.sort_values(sort_keys).copy()
    grouped = per_date.groupby(keys)[cols] if keys else per_date[cols]
    prior = grouped.cumsum() - per_date[cols]
    out = per_date[sort_keys].copy()
    out[[f"prior_{c}" for c in cols]] = prior.to_numpy()
    return out


def shrink(total, balls, prior_rate, weight=SHRINK_BALLS):
    return (total + weight * prior_rate) / (balls + weight)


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
    df["phase"] = phase_of_over(df["over"])
    return df


# ---------------------------------------------------------------- league / venue

LEAGUE_AGG = dict(
    runs=("total_runs", "sum"),
    legal=("is_legal_ball", "sum"),
    conceded=("bowler_conceded", "sum"),
    bowler_wkts=("is_bowler_wicket", "sum"),
    bat_runs=("batsman_runs", "sum"),
    faced=("is_ball_faced", "sum"),
)


def league_rate_columns(t: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    legal = t[f"{prefix}legal"].replace(0, np.nan)
    return pd.DataFrame({
        "league_rr_per_ball": t[f"{prefix}runs"] / legal,
        "league_conceded_per_ball": t[f"{prefix}conceded"] / legal,
        "league_wkt_per_ball": t[f"{prefix}bowler_wkts"] / legal,
        "league_runs_per_faced": t[f"{prefix}bat_runs"] / t[f"{prefix}faced"].replace(0, np.nan),
    }, index=t.index)


def league_rates(df: pd.DataFrame) -> pd.DataFrame:
    """League-wide rates per ball from strictly earlier dates."""
    per_date = df.groupby("date").agg(**LEAGUE_AGG).reset_index()
    p = prior_totals(per_date, None, list(LEAGUE_AGG))
    return pd.concat([p[["date"]], league_rate_columns(p, "prior_")], axis=1)


def venue_rr(runs, legal, league_rr):
    return (runs + VENUE_PRIOR_BALLS * league_rr) / (legal + VENUE_PRIOR_BALLS)


def venue_multipliers(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    per_match = df.groupby(["match_id", "venue", "date"], dropna=False).agg(
        runs=("total_runs", "sum"), legal=("is_legal_ball", "sum")).reset_index()
    per_date = per_match.groupby(["venue", "date"], dropna=False)[["runs", "legal"]].sum().reset_index()
    p = prior_totals(per_date, "venue", ["runs", "legal"]).merge(league, on="date")

    league_rr = p["league_rr_per_ball"]
    p["venue_multiplier"] = (venue_rr(p["prior_runs"], p["prior_legal"], league_rr) / (league_rr + SM_EPS)).fillna(1.0)

    return per_match[["match_id", "venue", "date"]].merge(
        p[["venue", "date", "venue_multiplier"]], on=["venue", "date"], how="left")[["match_id", "venue_multiplier"]]


# ---------------------------------------------------------------- bowlers

def bowler_per_date(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    per_match = df.groupby(keys + ["match_id", "date"]).agg(
        conceded=("bowler_conceded", "sum"),
        legal=("is_legal_ball", "sum"),
        wkts=("is_bowler_wicket", "sum"),
        venue_multiplier=("venue_multiplier", "first"),
    ).reset_index()
    per_match["adj_conceded"] = per_match["conceded"] / per_match["venue_multiplier"]
    return per_match.groupby(keys + ["date"])[["conceded", "adj_conceded", "legal", "wkts"]].sum().reset_index()


def bowler_stats(df: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    per_date = bowler_per_date(df, ["bowler"])
    p = prior_totals(per_date, "bowler", ["conceded", "adj_conceded", "legal", "wkts"]).merge(league, on="date")

    balls = p["prior_legal"]
    out = p[["bowler", "date"]].copy()
    out["bowler_prior_balls"] = balls.astype(int)
    out["bowler_raw_economy"] = (6 * p["prior_conceded"] / (balls + SM_EPS)).where(balls > 0)
    out["bowler_adjusted_economy"] = 6 * shrink(p["prior_adj_conceded"], balls, p["league_conceded_per_ball"])
    out["bowler_wicket_rate"] = shrink(p["prior_wkts"], balls, p["league_wkt_per_ball"])
    return out


def all_dates(df: pd.DataFrame) -> pd.Index:
    """Sorted match dates, keeping the column's datetime unit for merges."""
    return pd.Index(df["date"].drop_duplicates().sort_values().to_numpy(), name="date")


def phase_percentiles(per_date: pd.DataFrame, dates: pd.Index, strictly_prior: bool = True) -> pd.DataFrame:
    """Per (phase, date): 75th-pct economy and 25th-pct wicket rate across bowlers
    with PHASE_MIN_BALLS+ balls in that phase. strictly_prior=False includes the
    date itself (used for the end-of-data snapshot)."""
    rows = []
    for phase, g in per_date.groupby("phase"):
        cum = {}
        for col in ("adj_conceded", "legal", "wkts"):
            wide = g.pivot_table(index="date", columns="bowler", values=col, aggfunc="sum")
            wide = wide.reindex(dates).fillna(0).cumsum()
            cum[col] = wide.shift(1) if strictly_prior else wide
        qualified = cum["legal"] >= PHASE_MIN_BALLS
        econ = (6 * cum["adj_conceded"] / (cum["legal"] + SM_EPS)).where(qualified)
        wkt = (cum["wkts"] / (cum["legal"] + SM_EPS)).where(qualified)
        rows.append(pd.DataFrame({
            "phase": phase, "date": dates,
            "phase_p75_economy": econ.quantile(0.75, axis=1).to_numpy(),
            "phase_p25_wkt_per_ball": wkt.quantile(0.25, axis=1).to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def phase_league_rates(df: pd.DataFrame) -> pd.DataFrame:
    per_date = df.groupby(["phase", "date"]).agg(
        conceded=("bowler_conceded", "sum"), legal=("is_legal_ball", "sum"),
        wkts=("is_bowler_wicket", "sum")).reset_index()
    p = prior_totals(per_date, "phase", ["conceded", "legal", "wkts"])
    legal = p["prior_legal"].replace(0, np.nan)
    p["phase_league_economy"] = 6 * p["prior_conceded"] / legal
    p["phase_league_wkt_per_ball"] = p["prior_wkts"] / legal
    p["phase_league_share"] = p["prior_legal"] / p.groupby("date")["prior_legal"].transform("sum").replace(0, np.nan)
    return p[["phase", "date", "phase_league_economy", "phase_league_wkt_per_ball", "phase_league_share"]]


def role_ratio(phase_balls, total_balls, league_share):
    """Bowler's share of his balls in this phase / the league's share (NaN -> 1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (np.asarray(phase_balls, float) / np.asarray(total_balls, float)) / np.asarray(league_share, float)
    return np.clip(np.nan_to_num(r, nan=1.0, posinf=1.0), ROLE_RATIO_FLOOR, 1.0)


def phase_shrunk(adj_conceded, wkts, balls, league_econ, league_wkt, p75_econ, p25_wkt, ratio):
    """Shrink toward the league phase average; toward the unfavourable
    percentile (and harder) when the bowler is thin or out of role in the phase."""
    balls = np.asarray(balls, float)
    league_econ, league_wkt = np.asarray(league_econ, float), np.asarray(league_wkt, float)
    p75_econ = np.where(np.isnan(p75_econ), league_econ, p75_econ)
    p25_wkt = np.where(np.isnan(p25_wkt), league_wkt, p25_wkt)
    unfav = np.where(balls < PHASE_MIN_BALLS, 1.0, 1.0 - ratio)
    econ_prior = league_econ + unfav * (p75_econ - league_econ)
    wkt_prior = league_wkt + unfav * (p25_wkt - league_wkt)
    weight = PHASE_SHRINK_BALLS / ratio ** 2
    econ = 6 * shrink(np.asarray(adj_conceded, float), balls, econ_prior / 6, weight)
    wkt = shrink(np.asarray(wkts, float), balls, wkt_prior, weight)
    return econ, wkt


def bowler_phase_stats(df: pd.DataFrame) -> pd.DataFrame:
    per_date = bowler_per_date(df, ["bowler", "phase"])
    p = prior_totals(per_date, ["bowler", "phase"], ["adj_conceded", "legal", "wkts"])
    totals = prior_totals(bowler_per_date(df, ["bowler"]), "bowler", ["legal"]).rename(
        columns={"prior_legal": "prior_total_legal"})
    dates = all_dates(df)
    p = (p.merge(phase_league_rates(df), on=["phase", "date"], how="left")
          .merge(phase_percentiles(per_date, dates), on=["phase", "date"], how="left")
          .merge(totals, on=["bowler", "date"], how="left"))

    ratio = role_ratio(p["prior_legal"], p["prior_total_legal"], p["phase_league_share"])
    econ, wkt = phase_shrunk(p["prior_adj_conceded"], p["prior_wkts"], p["prior_legal"],
                             p["phase_league_economy"], p["phase_league_wkt_per_ball"],
                             p["phase_p75_economy"].to_numpy(), p["phase_p25_wkt_per_ball"].to_numpy(), ratio)
    out = p[["bowler", "phase", "date"]].copy()
    out["bowler_phase_prior_balls"] = p["prior_legal"].astype(int)
    out["bowler_phase_role_ratio"] = ratio
    out["bowler_phase_adj_economy"] = econ
    out["bowler_phase_wicket_rate"] = wkt
    return out


# ---------------------------------------------------------------- strikers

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


# ---------------------------------------------------------------- snapshot

def build_snapshot(df: pd.DataFrame) -> dict:
    """Every stat from all matches: current form going into the next match."""
    totals = pd.DataFrame([{name: df[src].sum() for name, (src, _) in LEAGUE_AGG.items()}])
    league = league_rate_columns(totals).iloc[0]

    # Venues
    vt = df.groupby("venue").agg(runs=("total_runs", "sum"), legal=("is_legal_ball", "sum"))
    venue_mult = venue_rr(vt["runs"], vt["legal"], league["league_rr_per_ball"]) / league["league_rr_per_ball"]

    # Overall bowler form
    bt = bowler_per_date(df, ["bowler"]).groupby("bowler")[["conceded", "adj_conceded", "legal", "wkts"]].sum()
    bowlers = pd.DataFrame({
        "balls": bt["legal"],
        "raw_economy": 6 * bt["conceded"] / (bt["legal"] + SM_EPS),
        "bowler_adjusted_economy": 6 * shrink(bt["adj_conceded"], bt["legal"], league["league_conceded_per_ball"]),
        "bowler_wicket_rate": shrink(bt["wkts"], bt["legal"], league["league_wkt_per_ball"]),
    })

    # Phase form
    per_date = bowler_per_date(df, ["bowler", "phase"])
    pt = per_date.groupby(["bowler", "phase"])[["adj_conceded", "legal", "wkts"]].sum()
    lt = df.groupby("phase").agg(conceded=("bowler_conceded", "sum"), legal=("is_legal_ball", "sum"),
                                 wkts=("is_bowler_wicket", "sum"))
    pct = phase_percentiles(per_date, all_dates(df), strictly_prior=False)
    pct = pct[pct["date"] == df["date"].max()].set_index("phase")

    # Every bowler gets a row for every phase, even with no balls there.
    full = pd.MultiIndex.from_product([bowlers.index, PHASES], names=["bowler", "phase"])
    pt = pt.reindex(full).fillna(0)
    ph = pt.index.get_level_values("phase")
    bw = pt.index.get_level_values("bowler")
    ratio = role_ratio(pt["legal"].to_numpy(), bowlers["balls"].reindex(bw).to_numpy(),
                       (lt["legal"] / lt["legal"].sum()).reindex(ph).to_numpy())
    econ, wkt = phase_shrunk(
        pt["adj_conceded"].to_numpy(), pt["wkts"].to_numpy(), pt["legal"].to_numpy(),
        (6 * lt["conceded"] / (lt["legal"] + SM_EPS)).reindex(ph).to_numpy(),
        (lt["wkts"] / (lt["legal"] + SM_EPS)).reindex(ph).to_numpy(),
        pct["phase_p75_economy"].reindex(ph).to_numpy(),
        pct["phase_p25_wkt_per_ball"].reindex(ph).to_numpy(), ratio)
    phase = pd.DataFrame({"phase_balls": pt["legal"].to_numpy(),
                          "role_ratio": ratio,
                          "bowler_phase_adj_economy": econ,
                          "bowler_phase_wicket_rate": wkt}, index=full)

    return {
        "league": league,
        "league_strike_rate": 100 * league["league_runs_per_faced"],
        "venue_multiplier": venue_mult,
        "bowlers": bowlers,
        "bowler_phase": phase,
        "phase_p75_economy": pct["phase_p75_economy"],
        "phase_league_economy": 6 * lt["conceded"] / (lt["legal"] + SM_EPS),
        "as_of": df["date"].max(),
    }


# ---------------------------------------------------------------- output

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


def main() -> None:
    df = add_ball_helpers(pd.read_pickle(INPUT_PATH))
    league = league_rates(df)

    df = df.merge(venue_multipliers(df, league), on="match_id", how="left")
    df = df.merge(league, on="date", how="left")
    df = df.merge(bowler_stats(df, league), on=["bowler", "date"], how="left")
    df = df.merge(bowler_phase_stats(df), on=["bowler", "phase", "date"], how="left")
    df = df.merge(striker_stats(df, league), on=["batter", "date"], how="left")
    df = df.sort_values(["match_id", "innings", "over", "delivery"], kind="stable").reset_index(drop=True)

    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_pickle(OUTPUT_PICKLE)
    print(f"Saved {len(df):,} rows x {df.shape[1]} columns to {OUTPUT_PARQUET} (and .pkl)")
    vm = df.drop_duplicates("match_id")["venue_multiplier"]
    print(f"venue_multiplier range: {vm.min():.3f} to {vm.max():.3f}\n")

    snapshot = build_snapshot(df)
    pd.to_pickle(snapshot, SNAPSHOT_PATH)
    print(f"Saved current-form snapshot (all matches to {snapshot['as_of']:%Y-%m-%d}) to {SNAPSHOT_PATH}")
    print("Phase priors for thin samples (75th-pct economy) vs league phase economy:")
    for ph in PHASES:
        print(f"  {ph:<6} p75 {snapshot['phase_p75_economy'][ph]:.2f} vs league {snapshot['phase_league_economy'][ph]:.2f}")
    print()

    print_summary(df)


if __name__ == "__main__":
    main()
