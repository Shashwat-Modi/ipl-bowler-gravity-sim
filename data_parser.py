"""Flatten Cricsheet ball-by-ball JSON files into one table of deliveries.

Cricsheet nesting:
    info.venue, info.teams, info.toss
    innings[] -> { team, overs[] -> { over, deliveries[] -> {
        batter, bowler, non_striker, runs: {batter, extras, total},
        extras?: {wides|noballs|byes|legbyes: n},
        wickets?: [{player_out, kind}] } } }

Super-over innings are skipped so that innings is always 1 or 2, which keeps
later run-rate and pressure features clean.

Outputs data/processed_deliveries.csv and data/processed_deliveries.parquet
(Parquet keeps the data types).
"""

import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data") / "raw"
CSV_PATH = Path("data") / "processed_deliveries.csv"
PARQUET_PATH = Path("data") / "processed_deliveries.parquet"

# Cricsheet uses different names for the same ground across seasons.
VENUE_ALIASES = {
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh":
        "Maharaja Yadavindra Singh International Cricket Stadium, Mullanpur",
}

# Wides and no-balls don't count as one of the over's six balls.
ILLEGAL_EXTRAS = {"wides", "noballs"}

# Dismissals not credited to the bowler.
NON_BOWLER_DISMISSALS = {"run out", "retired hurt", "retired out", "obstructing the field"}

COLUMNS = [
    "match_id", "date", "season", "venue", "is_rain_shortened", "target", "target_overs",
    "batting_team", "bowling_team", "toss_winner", "toss_decision",
    "innings", "over", "delivery", "legal_ball_number",
    "batter", "non_striker", "bowler",
    "batsman_runs", "extra_runs", "total_runs", "extras_type",
    "is_wicket", "is_bowler_wicket", "player_out", "dismissal_type",
]


def parse_match(path: Path) -> list[dict]:
    """Return one dict per delivery for a single match file."""
    with open(path, encoding="utf-8") as f:
        match = json.load(f)

    info = match.get("info") or {}
    venue = info.get("venue")
    venue = VENUE_ALIASES.get(venue, venue)
    teams = info.get("teams") or []
    toss = info.get("toss") or {}
    outcome = info.get("outcome") or {}
    dates = info.get("dates") or [None]
    scheduled_overs = info.get("overs", 20)

    all_innings = [inn for inn in match.get("innings") or [] if not inn.get("super_over")]
    chase_target = (all_innings[1].get("target") or {}) if len(all_innings) > 1 else {}
    target_overs = chase_target.get("overs")

    # Shortened if: a DLS-style method was used, the chase was cut to fewer
    # overs before it started, or the match was abandoned (no result).
    is_rain_shortened = bool(
        outcome.get("method")
        or (target_overs is not None and target_overs < scheduled_overs)
        or outcome.get("result") == "no result"
    )

    season = str(info.get("season", ""))
    match_info = {
        "match_id": path.stem,
        "date": dates[0],
        # Season is the year, e.g. "2023" (or "2007/08" style -> 2007).
        "season": int(season[:4]) if season[:4].isdigit() else None,
        "venue": venue,
        "is_rain_shortened": is_rain_shortened,
        "toss_winner": toss.get("winner"),
        "toss_decision": toss.get("decision"),
    }
    rows = []

    for innings_number, innings in enumerate(all_innings, start=1):
        # Target only applies to the chase (innings 2).
        innings_target = chase_target.get("runs") if innings_number == 2 else None
        innings_target_overs = target_overs if innings_number == 2 else None

        batting_team = innings.get("team")
        other_teams = [t for t in teams if t != batting_team]
        bowling_team = other_teams[0] if len(other_teams) == 1 else None

        for over in innings.get("overs") or []:
            legal_balls_done = 0

            # delivery = position within the over (1-based), counting every ball.
            for delivery_number, ball in enumerate(over.get("deliveries") or [], start=1):
                runs = ball.get("runs") or {}
                extras = ball.get("extras") or {}
                wickets = ball.get("wickets") or []

                # legal_ball_number follows scorecard style: a wide or no-ball
                # shares the number of the legal ball that replaces it.
                legal_ball_number = legal_balls_done + 1
                if not ILLEGAL_EXTRAS & extras.keys():
                    legal_balls_done += 1

                kinds = [w.get("kind") for w in wickets]
                rows.append({
                    **match_info,
                    "target": innings_target,
                    "target_overs": innings_target_overs,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "innings": innings_number,
                    "over": over.get("over"),
                    "delivery": delivery_number,
                    "legal_ball_number": legal_ball_number,
                    "batter": ball.get("batter"),
                    "non_striker": ball.get("non_striker"),
                    "bowler": ball.get("bowler"),
                    "batsman_runs": runs.get("batter", 0),
                    "extra_runs": runs.get("extras", 0),
                    "total_runs": runs.get("total", 0),
                    # e.g. "wides", or "noballs+legbyes" when two apply.
                    "extras_type": "+".join(sorted(extras)) or None,
                    "is_wicket": bool(wickets),
                    "is_bowler_wicket": any(k not in NON_BOWLER_DISMISSALS for k in kinds),
                    # Joined with ";" in the rare case of two dismissals on one ball.
                    "player_out": ";".join(w.get("player_out") or "" for w in wickets) or None,
                    "dismissal_type": ";".join(k or "" for k in kinds) or None,
                })

    return rows


def validate_targets(df: pd.DataFrame) -> None:
    """Check first-innings total + 1 == target for every full-length match.

    This checks the whole parse at once: a dropped or double-counted ball
    anywhere in innings 1 would break it.
    """
    full = df[~df["is_rain_shortened"]]
    first_totals = full[full["innings"] == 1].groupby("match_id")["total_runs"].sum()
    targets = full[full["innings"] == 2].groupby("match_id")["target"].first()
    check = pd.concat({"first_total": first_totals, "target": targets}, axis=1).dropna()

    bad = check[check["first_total"] + 1 != check["target"]]
    if not bad.empty:
        print(bad)
    assert bad.empty, f"{len(bad)} matches failed the target check"
    print(f"Validation passed: first-innings total + 1 == target for all {len(check)} full-length matches")


def main() -> None:
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files found in {RAW_DIR}. Run data_ingestion.py first.")

    rows = []
    for path in files:
        try:
            rows.extend(parse_match(path))
        except (json.JSONDecodeError, OSError) as err:
            print(f"Skipping {path.name}: {err}")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = df["season"].astype("Int64")
    # Nullable ints: target is empty on first-innings rows.
    df["target"] = df["target"].astype("Int64")
    df["target_overs"] = df["target_overs"].astype("Int64")

    validate_targets(df)

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    df.to_parquet(PARQUET_PATH, index=False)

    print(f"Parsed {len(files)} files into {len(df):,} deliveries")
    print(f"Saved to {CSV_PATH} and {PARQUET_PATH}")


if __name__ == "__main__":
    main()
