"""RR's core 2026 attack and each bowler's role, derived from the data.

- Core = the 5 bowlers with the most legal balls for Rajasthan Royals in 2026.
- Role (Cricsheet has no bowling-style field, so this comes from usage): a
  bowler who bowls MIDDLE_SHARE or more of his 2023-2026 balls in overs 7-15
  is a middle-overs (spin) bowler; everyone else is a pace / new-ball / death
  bowler. For the 2026 core this splits Jadeja (96% middle) and Yash Raj
  Punja (87%) from Archer (17%), Burger (23%) and Brijesh Sharma (40%).
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data") / "features_with_players.parquet"
TEAM = "Rajasthan Royals"
SEASON = 2026
N_CORE = 5
MIDDLE_SHARE = 0.70
PACE, MIDDLE = "pace", "middle-overs spin"


@lru_cache(maxsize=1)
def _legal_balls() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH, columns=["season", "bowling_team", "bowler", "phase", "is_legal_ball"])
    return df[df["is_legal_ball"]]


def rr_overs_2026() -> pd.Series:
    df = _legal_balls()
    rr = df[(df["season"] == SEASON) & (df["bowling_team"] == TEAM)]
    return (rr.groupby("bowler").size() / 6).sort_values(ascending=False)


def core_bowlers() -> list[str]:
    return list(rr_overs_2026().index[:N_CORE])


def roles(bowlers: list[str]) -> dict[str, str]:
    df = _legal_balls()
    share = df[df["bowler"].isin(bowlers)].groupby("bowler")["phase"].apply(lambda s: (s == "Mid").mean())
    return {b: MIDDLE if share[b] >= MIDDLE_SHARE else PACE for b in bowlers}


def middle_share(bowlers: list[str]) -> pd.Series:
    df = _legal_balls()
    return df[df["bowler"].isin(bowlers)].groupby("bowler")["phase"].apply(lambda s: (s == "Mid").mean())


def short_codes(bowlers: list[str]) -> dict[str, str]:
    """3-letter codes from surnames (first names for very common surnames or clashes)."""
    common = {"Sharma", "Singh", "Kumar", "Khan", "Yadav", "Patel"}
    codes = {b: (b.split()[0] if b.split()[-1] in common else b.split()[-1])[:3].upper() for b in bowlers}
    clash = {c for c in codes.values() if list(codes.values()).count(c) > 1}
    return {b: (b.split()[0][:3].upper() if c in clash else c) for b, c in codes.items()}
