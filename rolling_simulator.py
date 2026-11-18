"""Rolling-window search: when is the Change-of-Pace Trap most effective?

For every start_over from 1 to 17, simulate the 4-over block
start_over .. start_over + 3 in a 200-run chase under two plans:
    A (Baseline): Bumrah, Sandeep, Bumrah, Sandeep
    B (The Trap): Bumrah, Bumrah, Sandeep, Sandeep
and record Trap minus Baseline for runs conceded and wickets taken.

Starting state for each start_over: the average position at the start of that
over in real full-length chases of 185-215 (2023-2026): score, wickets, both
batters' balls faced and the 12-ball dot rate. RRR follows from the score.

Uses the engine in simulator.py, with the same random seed for both plans
(common random numbers), so the delta isn't swamped by luck.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from simulator import PLANS, load_inputs, simulate
from train_model import MODEL_PATH

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

DATA_PATH = Path("data") / "features_with_players.parquet"
TARGET = 200
TARGET_BAND = (185, 215)
START_OVERS = range(1, 18)
N_SIMS = 1000
SEED = SM_SEED


def reference_chases(df: pd.DataFrame) -> pd.DataFrame:
    lo, hi = TARGET_BAND
    chases = df[(df["innings"] == 2) & ~df["is_rain_shortened"] & df["target"].between(lo, hi)].copy()
    chases["wickets_fallen"] = (chases.groupby("match_id")["is_wicket"].cumsum() - chases["is_wicket"])
    return chases


def non_striker_faced(chases: pd.DataFrame, first_balls: pd.DataFrame) -> pd.Series:
    """Balls the non-striker had faced before each of `first_balls`."""
    faced = (~chases["extras_type"].fillna("").str.contains("wides")).astype(int)
    chases = chases.assign(_faced=faced, _pos=np.arange(len(chases)))
    out = {}
    for idx, row in first_balls.iterrows():
        inn = chases[chases["match_id"] == row["match_id"]]
        before = inn[inn["_pos"] < chases.loc[idx, "_pos"]]
        out[idx] = before.loc[before["batter"] == row["non_striker"], "_faced"].sum()
    return pd.Series(out)


def starting_states(df: pd.DataFrame) -> tuple[dict[int, dict], int]:
    chases = reference_chases(df)
    n_chases = chases["match_id"].nunique()
    states = {}
    for start_over in START_OVERS:
        legal_before = 6 * (start_over - 1)
        if legal_before == 0:
            states[start_over] = {"score": 0, "wickets": 0, "legal": 0, "striker_faced": 0,
                                  "non_striker_faced": 0, "window_dots": 0, "innings_alive": n_chases}
            continue
        # First ball of the over in each chase still going at that point.
        first = chases[(chases["over"] == start_over - 1) & (chases["delivery"] == 1)]
        ns = non_striker_faced(chases, first)
        dot_pct = first["rolling_12_ball_dot_pct"].mean()
        states[start_over] = {
            "score": int(round(first["runs_before"].mean())),
            "wickets": int(round(first["wickets_fallen"].mean())),
            "legal": legal_before,
            "striker_faced": int(round(first["striker_balls_faced"].mean())),
            "non_striker_faced": int(round(ns.mean())),
            "window_dots": 0 if np.isnan(dot_pct) else int(round(dot_pct * 12 / 100)),
            "innings_alive": len(first),
        }
    return states, n_chases


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    model, bowlers, league_sr = load_inputs(df)
    states, n_chases = starting_states(df)

    rows = []
    for start_over, st in states.items():
        start = {k: v for k, v in st.items() if k != "innings_alive"} | {"target": TARGET}
        a = simulate(PLANS["Standard Alternating"], model, bowlers, league_sr, start, N_SIMS, SEED)
        b = simulate(PLANS["The Trap"], model, bowlers, league_sr, start, N_SIMS, SEED)
        d_runs = b["runs"] - a["runs"]
        d_wkts = b["wickets"] - a["wickets"]
        balls_left = 120 - st["legal"]
        rows.append({
            "start_over": start_over,
            "block": f"{start_over}-{start_over + 3}",
            "start_state": f"{st['score']}/{st['wickets']}",
            "start_rrr": (TARGET - st["score"]) / (balls_left / 6),
            "baseline_runs": a["runs"].mean(),
            "trap_runs": b["runs"].mean(),
            "net_run_delta": d_runs.mean(),
            "run_delta_95": 1.96 * d_runs.std() / np.sqrt(N_SIMS),
            "baseline_wkts": a["wickets"].mean(),
            "net_wicket_delta": d_wkts.mean(),
            "wkt_delta_95": 1.96 * d_wkts.std() / np.sqrt(N_SIMS),
        })
    table = pd.DataFrame(rows).set_index("start_over")

    print("=" * 118)
    print(f"Rolling Trap search: 200-run chase, {N_SIMS:,} simulations per plan per block")
    print(f"Starting states: average of {n_chases} real full-length chases with targets "
          f"{TARGET_BAND[0]}-{TARGET_BAND[1]} (2023-2026)")
    print("=" * 118)
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nnet deltas = Trap minus Baseline (negative runs = Trap concedes fewer). "
          "*_95 = 95% Monte Carlo range for the delta.")

    best = table["net_run_delta"].idxmin()
    r = table.loc[best]
    significant = abs(r["net_run_delta"]) > r["run_delta_95"]
    n_sig = (table["net_run_delta"].abs() > table["run_delta_95"]).sum()
    print("\n" + "-" * 118)
    print(f"Most effective trigger: start the Trap at over {best} (overs {r['block']}, from {r['start_state']}, "
          f"RRR {r['start_rrr']:.2f})")
    print(f"  Runs: {r['baseline_runs']:.2f} -> {r['trap_runs']:.2f} "
          f"({r['net_run_delta']:+.2f} +/- {r['run_delta_95']:.2f}); "
          f"wickets {r['net_wicket_delta']:+.3f} +/- {r['wkt_delta_95']:.3f}")
    verdict = ("This gap is larger than the simulation noise." if significant else
               "This gap is within the simulation noise, so it is not a reliable edge.")
    print(f"  {verdict} {n_sig} of {len(table)} blocks show a run delta outside their noise range.")


if __name__ == "__main__":
    main()
