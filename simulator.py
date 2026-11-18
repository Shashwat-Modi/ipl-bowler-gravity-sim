"""Phase 6: Change-of-Pace Trap Simulator (Monte Carlo).

Start: end of over 12, innings 2, target 200, score 120/4 (RRR 10.0).
Simulate overs 13-16 under two bowling plans and compare runs and wickets:
    Standard Alternating: Bumrah, Sandeep, Bumrah, Sandeep
    The Trap:             Bumrah, Bumrah, Sandeep, Sandeep

Each ball, lgbm_model.pkl gives probabilities for
    0, 1, 2, 3, 4, 6, wicket, extra
and one outcome is drawn. State rules:
- striker_balls_faced, CRR, RRR, wickets_fallen and the 12-ball dot window
  update after every delivery.
- Strike rotates on 1s and 3s, and at the end of every over.
- A wicket brings in a new league-average batter on strike with 0 balls faced.
- "extra" is treated as a wide: 1 run, not a legal ball, not a ball faced.
- The chase stops early if the target is reached or the side is all out.

All 1,000 innings run side by side as arrays, so each ball is one model call.
Both plans use the same random seed (common random numbers), so the
difference between them isn't swamped by luck.
"""

import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from train_model import FEATURES, MODEL_PATH, RRR_CAP

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

DATA_PATH = Path("data") / "features_with_players.pkl"
SNAPSHOT_PATH = Path("data") / "player_snapshot.pkl"
PLOT_PATH = Path("plots") / "runs_conceded_histogram.png"

N_SIMS = 1000
SEED = SM_SEED

# Match situation at the end of over 12.
TARGET = 200
START_SCORE = 120
START_WICKETS = 4
START_LEGAL_BALLS = 72
TOTAL_BALLS = 120
# The two set batters' balls faced (assumed; league-average batters otherwise).
START_STRIKER_FACED = 15
START_NON_STRIKER_FACED = 10
# Last 12 balls start at the league-average dot rate (4 of 12 = 33%).
START_WINDOW_DOTS = 4

DEFAULT_START = {
    "target": TARGET,
    "score": START_SCORE,
    "wickets": START_WICKETS,
    "legal": START_LEGAL_BALLS,
    "striker_faced": START_STRIKER_FACED,
    "non_striker_faced": START_NON_STRIKER_FACED,
    "window_dots": START_WINDOW_DOTS,
}

BUMRAH, SANDEEP = "JJ Bumrah", "Sandeep Sharma"
PLANS = {
    "Standard Alternating": [BUMRAH, SANDEEP, BUMRAH, SANDEEP],
    "The Trap": [BUMRAH, BUMRAH, SANDEEP, SANDEEP],
}

OUTCOME_RUNS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "wicket": 0, "extra": 1}


def load_inputs(df: pd.DataFrame | None = None):
    if df is None:
        df = pd.read_pickle(DATA_PATH)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Each bowler's current form (all matches) from the player snapshot; the
    # model uses the phase-specific stats. `df` is kept for backward compatibility.
    snap = pd.read_pickle(SNAPSHOT_PATH)
    bowlers = {}
    for name in (BUMRAH, SANDEEP):
        o, ph = snap["bowlers"].loc[name], snap["bowler_phase"].loc[name]
        bowlers[name] = {
            "bowler_adjusted_economy": o["bowler_adjusted_economy"],
            "bowler_wicket_rate": o["bowler_wicket_rate"],
            "prior_balls": int(o["balls"]),
            "phase_econ": ph["bowler_phase_adj_economy"].to_dict(),
            "phase_wkt": ph["bowler_phase_wicket_rate"].to_dict(),
        }
    league_sr = float(snap["league_strike_rate"])
    return model, bowlers, league_sr


def simulate(plan: list[str], model, bowlers: dict, league_sr: float,
             start: dict | None = None, n_sims: int = N_SIMS, seed: int = SEED) -> dict:
    """Simulate len(plan) overs from `start` (defaults to DEFAULT_START)."""
    s = {**DEFAULT_START, **(start or {})}
    target = s["target"]
    rng = np.random.default_rng(seed)
    classes = list(model.classes_)
    runs_by_class = np.array([OUTCOME_RUNS[c] for c in classes])
    legal_by_class = np.array([c != "extra" for c in classes])
    wicket_class = classes.index("wicket")

    n = n_sims
    score = np.full(n, s["score"])
    wickets = np.full(n, s["wickets"])
    legal = np.full(n, s["legal"])
    striker_faced = np.full(n, s["striker_faced"])
    non_striker_faced = np.full(n, s["non_striker_faced"])
    # 12-ball dot window, oldest first.
    window = np.zeros((n, 12), dtype=bool)
    window[:, :s["window_dots"]] = True
    rng.permuted(window, axis=1, out=window)

    end_ball = s["legal"] + 6 * len(plan)
    runs_conceded = np.zeros(n)
    wickets_taken = np.zeros(n)
    per_bowler = {b: {"runs": np.zeros(n), "wkts": np.zeros(n)} for b in set(plan)}

    while True:
        active = (legal < end_ball) & (score < target) & (wickets < 10)
        if not active.any():
            break
        idx = np.flatnonzero(active)
        over_in_plan = (legal[idx] - s["legal"]) // 6
        bowler_names = np.array(plan)[over_in_plan]

        balls_left = TOTAL_BALLS - legal[idx]
        balls_done = legal[idx]
        # Match training: no run rate before the first legal ball,
        # no dot pct until 12 legal balls have been bowled.
        crr = np.where(balls_done > 0, score[idx] / np.maximum(balls_done, 1) * 6, np.nan)
        dot_pct = np.where(balls_done >= 12, 100 * window[idx].mean(axis=1), np.nan)
        ov = balls_done // 6
        phases = np.where(ov <= 5, "PP", np.where(ov <= 14, "Mid", "Death"))
        X = pd.DataFrame({
            "current_run_rate": crr,
            "required_run_rate": np.minimum((target - score[idx]) / (balls_left / 6 + SM_EPS), RRR_CAP),
            "rolling_12_ball_dot_pct": dot_pct,
            "striker_balls_faced": striker_faced[idx],
            "is_new_batter": (striker_faced[idx] < 6).astype(int),
            "legal_balls_before": legal[idx],
            "wickets_fallen": wickets[idx],
            "striker_adjusted_strike_rate": league_sr,
            "bowler_phase_adj_economy": [bowlers[b]["phase_econ"][p] for b, p in zip(bowler_names, phases)],
            "bowler_phase_wicket_rate": [bowlers[b]["phase_wkt"][p] for b, p in zip(bowler_names, phases)],
            "innings": 2,
            "venue_multiplier": 1.0,
        })[FEATURES]

        probs = model.predict_proba(X)
        # Draw one outcome per innings from its probabilities.
        u = rng.random(len(idx))[:, None]
        outcome = (probs.cumsum(axis=1) < u).sum(axis=1).clip(max=len(classes) - 1)

        runs = runs_by_class[outcome]
        is_legal = legal_by_class[outcome]
        is_wicket = outcome == wicket_class

        score[idx] += runs
        runs_conceded[idx] += runs
        wickets[idx] += is_wicket
        wickets_taken[idx] += is_wicket
        for b in set(plan):
            mask = bowler_names == b
            per_bowler[b]["runs"][idx[mask]] += runs[mask]
            per_bowler[b]["wkts"][idx[mask]] += is_wicket[mask]

        # Balls faced: legal balls only (extras are treated as wides).
        striker_faced[idx] += is_legal
        # Dot window: push legal balls in, dropping the oldest.
        li = idx[is_legal]
        window[li] = np.roll(window[li], -1, axis=1)
        window[li, -1] = runs[is_legal] == 0
        legal[idx] += is_legal

        # New batter on strike after a wicket.
        striker_faced[idx[is_wicket]] = 0

        # Strike rotation: odd runs off a legal ball, then again at over end.
        swap = is_legal & np.isin(runs, [1, 3])
        over_end = is_legal & (legal[idx] % 6 == 0)
        swap ^= over_end
        si = idx[swap]
        striker_faced[si], non_striker_faced[si] = non_striker_faced[si], striker_faced[si].copy()

    chase_won = score >= target
    balls_left = TOTAL_BALLS - legal
    rrr_after = np.where(chase_won | (balls_left == 0), np.nan,
                         (target - score) / np.maximum(balls_left, 1) * 6)
    return {
        "runs": runs_conceded, "wickets": wickets_taken, "rrr_after": rrr_after,
        "chase_won": chase_won, "all_out": wickets >= 10, "per_bowler": per_bowler,
    }


def summary_table(results: dict) -> pd.DataFrame:
    rows = {}
    for name, r in results.items():
        rows[name] = {
            "avg_runs_conceded": r["runs"].mean(),
            "runs_std": r["runs"].std(),
            "avg_wickets_taken": r["wickets"].mean(),
            "pct_2plus_wickets": 100 * (r["wickets"] >= 2).mean(),
            "avg_rrr_after_16": np.nanmean(r["rrr_after"]),
            "pct_chase_won_by_16": 100 * r["chase_won"].mean(),
        }
    return pd.DataFrame(rows).T


def plot_histogram(results: dict) -> None:
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    # Rajasthan Royals colours: navy and pink.
    colors = {"Standard Alternating": "#001D48", "The Trap": "#EA1A85"}

    all_runs = np.concatenate([r["runs"] for r in results.values()])
    bins = np.arange(all_runs.min() - 0.5, all_runs.max() + 2.5, 2)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    for name, r in results.items():
        ax.hist(r["runs"], bins=bins, histtype="step", linewidth=2, color=colors[name],
                label=f"{name} (avg {r['runs'].mean():.1f})")
        ax.axvline(r["runs"].mean(), color=colors[name], linewidth=1.5, linestyle="--")

    ax.set_title(f"Runs conceded in overs 13-16 ({N_SIMS:,} simulated chases each)",
                 color=ink, fontsize=12, loc="left", pad=12)
    ax.set_xlabel("Runs conceded", color=ink2)
    ax.set_ylabel("Simulations", color=ink2)
    ax.tick_params(colors=ink2)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    legend = ax.legend(frameon=False, loc="upper right")
    for text in legend.get_texts():
        text.set_color(ink)
    ax.text(0, -0.16, "Dashed lines: averages. Start: 120/4 after 12 overs, target 200.",
            transform=ax.transAxes, color=ink2, fontsize=8)

    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, facecolor=surface)
    plt.close(fig)


def main() -> None:
    model, bowlers, league_sr = load_inputs()

    print("=" * 88)
    print("PHASE 6: Change-of-Pace Trap Simulator")
    print("=" * 88)
    print(f"Start: end of over 12, chasing {TARGET}, {START_SCORE}/{START_WICKETS}, "
          f"RRR {(TARGET - START_SCORE) / ((TOTAL_BALLS - START_LEGAL_BALLS) / 6):.1f}")
    for name, s in bowlers.items():
        print(f"  {name:<15} adjusted economy {s['bowler_adjusted_economy']:.2f}, "
              f"balls per wicket {1 / s['bowler_wicket_rate']:.1f} ({s['prior_balls']} prior balls)")
    print(f"  Batters: league-average strike rate {league_sr:.1f}, "
          f"balls faced {START_STRIKER_FACED} and {START_NON_STRIKER_FACED}\n")

    results = {name: simulate(plan, model, bowlers, league_sr) for name, plan in PLANS.items()}

    table = summary_table(results)
    print(f"Overs 13-16, {N_SIMS:,} simulations per plan")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))

    a, b = results["Standard Alternating"], results["The Trap"]
    diff_runs = b["runs"] - a["runs"]
    diff_wkts = b["wickets"] - a["wickets"]
    se_runs = diff_runs.std() / np.sqrt(N_SIMS)
    se_wkts = diff_wkts.std() / np.sqrt(N_SIMS)
    print(f"\nThe Trap minus Standard: {diff_runs.mean():+.2f} runs (+/- {1.96 * se_runs:.2f}), "
          f"{diff_wkts.mean():+.3f} wickets (+/- {1.96 * se_wkts:.3f})  [95% Monte Carlo range]")

    print("\nPer bowler (average over simulations):")
    for name, r in results.items():
        parts = [f"{bw}: {v['runs'].mean():.1f} runs, {v['wkts'].mean():.2f} wkts"
                 for bw, v in r["per_bowler"].items()]
        print(f"  {name:<21} " + " | ".join(sorted(parts)))

    plot_histogram(results)
    print(f"\nHistogram saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
