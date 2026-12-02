"""Shared engine for the sanity matrix, the RR optimizer and the pitch analysis.

- Context: model + current-form snapshot (player_features.py) + typical match states.
- build_X: model inputs for any bowler / over / match state.
- expected_over: deterministic "expected value" projection of one over for
  many states at once (used by the search, where speed matters).
- simulate_innings: full ball-by-ball Monte Carlo for one or many 20-over
  schedules. Common random numbers: simulation i of every schedule uses the
  same stream of uniforms (one per delivery), so differences between schedules
  aren't drowned in sampling noise.
- A synthetic "League Average" bowler (league phase economy and wicket rate)
  is available for calibration checks.
- Match-conditions random effect (fitted in calibration.py): the ball model
  only knows the bowler, the venue's average and the striker's average form,
  so on its own it makes every innings too alike (too few 230s and 140s). Each
  simulated innings draws theta ~ Normal(mu, sigma) and tilts every ball's
  outcome probabilities by exp(theta * runs) - a good batting day or a
  flat pitch shifts all balls toward boundaries together. mu and sigma are
  fitted to the mean and spread of real first-innings totals and checked on
  real chase success rates. The expected-value engine uses theta = mu.

Conventions: overs are 0-based internally (0 = first over). Extras are treated
as wides (1 run, not a legal ball, not a ball faced). Batters are
league-average; a wicket brings a new batter on strike with 0 balls faced.
"""

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from player_features import PHASES
from structured_model import STRUCTURED_PATH
from train_model import FEATURES, MODEL_PATH, RRR_CAP

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

DATA_PATH = Path("data") / "features_with_players.parquet"
SNAPSHOT_PATH = Path("data") / "player_snapshot.pkl"

TOTAL_BALLS = 120
OUTCOME_RUNS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "wicket": 0, "extra": 1}
CHASE_TARGET_BAND = (185, 215)
LEAGUE_AVG = "League Average"
# Ball model: "structured" (context LightGBM + monotone bowler layer, structured_model.py; default)
# or "free" (train_model.py). Set IPL_BALL_MODEL=free to reproduce the earlier free-model results.
MODEL_KIND = os.environ.get("IPL_BALL_MODEL", "structured")
assert MODEL_KIND in ("structured", "free"), MODEL_KIND
BALL_MODEL_PATH = STRUCTURED_PATH if MODEL_KIND == "structured" else MODEL_PATH
CALIBRATION_PATH = Path("data") / ("sim_calibration_structured.json" if MODEL_KIND == "structured"
                                   else "sim_calibration.json")
MAX_DELIVERIES = 200    # random numbers drawn per simulated innings
SIM_CHUNK_ROWS = 80_000


@dataclass
class Context:
    model: object
    classes: list
    runs: np.ndarray            # runs per class
    is_legal: np.ndarray        # legal ball per class
    i_wicket: int
    i_extra: int
    i_zero: int
    bowler_phase: pd.DataFrame
    bowler_index: pd.Index      # name -> row of phase_econ / phase_wkt
    phase_econ: np.ndarray      # (bowlers, 3 phases)
    phase_wkt: np.ndarray
    league_sr: float
    venue_multiplier: pd.Series
    typical: dict               # innings -> DataFrame indexed by 0-based over
    tilt_mu: float = 0.0        # match-conditions random effect (see module doc)
    tilt_sigma: float = 0.0


def tilt(ctx: Context, p: np.ndarray, theta) -> np.ndarray:
    """Exponentially tilt outcome probabilities toward runs (theta > 0) or away."""
    theta = np.asarray(theta, dtype=float)
    if not np.any(theta):
        return p
    w = p * np.exp(np.multiply.outer(theta, ctx.runs) if theta.ndim else theta * ctx.runs)
    return w / (w.sum(axis=1, keepdims=True) + SM_EPS)


def phase_index(over0) -> np.ndarray:
    """0-based over -> 0 (PP), 1 (Mid), 2 (Death)."""
    over0 = np.asarray(over0)
    return np.where(over0 <= 5, 0, np.where(over0 <= 14, 1, 2))


def typical_states(df: pd.DataFrame, innings: int) -> pd.DataFrame:
    """Average match state at the first ball of each over, from real innings.
    Innings 1: all full-length matches. Innings 2: chases of 185-215."""
    sub = df[(df["innings"] == innings) & ~df["is_rain_shortened"]].copy()
    if innings == 2:
        sub = sub[sub["target"].between(*CHASE_TARGET_BAND)]
    sub["wickets_fallen"] = sub.groupby("match_id")["is_wicket"].cumsum() - sub["is_wicket"]
    first = sub[sub["delivery"] == 1].groupby("over").agg(
        score=("runs_before", "mean"), wickets=("wickets_fallen", "mean"),
        faced=("striker_balls_faced", "mean"), dot_pct=("rolling_12_ball_dot_pct", "mean"),
        innings_count=("match_id", "nunique"))
    return first


def load_context(calibrated: bool = True) -> Context:
    with open(BALL_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    snap = pd.read_pickle(SNAPSHOT_PATH)
    df = pd.read_parquet(DATA_PATH)
    classes = list(model.classes_)

    # Add a league-average bowler (raw league phase economy and wicket rate).
    legal = df[df["is_legal_ball"]]
    lg = legal.groupby("phase").agg(conceded=("bowler_conceded", "sum"), n=("is_legal_ball", "size"),
                                    wkts=("is_bowler_wicket", "sum")).reindex(PHASES)
    league_rows = pd.DataFrame({
        "phase_balls": 0.0, "role_ratio": 1.0,
        "bowler_phase_adj_economy": (6 * lg["conceded"] / (lg["n"] + SM_EPS)).to_numpy(),
        "bowler_phase_wicket_rate": (lg["wkts"] / (lg["n"] + SM_EPS)).to_numpy(),
    }, index=pd.MultiIndex.from_product([[LEAGUE_AVG], PHASES], names=["bowler", "phase"]))
    phase = pd.concat([snap["bowler_phase"], league_rows])
    names = pd.Index(phase.index.get_level_values("bowler").unique())
    econ = phase["bowler_phase_adj_economy"].unstack("phase").reindex(index=names, columns=PHASES)
    wkt = phase["bowler_phase_wicket_rate"].unstack("phase").reindex(index=names, columns=PHASES)

    return Context(
        model=model,
        classes=classes,
        runs=np.array([OUTCOME_RUNS[c] for c in classes], dtype=float),
        is_legal=np.array([c != "extra" for c in classes]),
        i_wicket=classes.index("wicket"),
        i_extra=classes.index("extra"),
        i_zero=classes.index("0"),
        bowler_phase=phase,
        bowler_index=names,
        phase_econ=econ.to_numpy(),
        phase_wkt=wkt.to_numpy(),
        league_sr=float(snap["league_strike_rate"]),
        venue_multiplier=snap["venue_multiplier"],
        typical={1: typical_states(df, 1), 2: typical_states(df, 2)},
        **(load_calibration() if calibrated else {}),
    )


def load_calibration() -> dict:
    if not CALIBRATION_PATH.exists():
        print(f"  [match_engine] {CALIBRATION_PATH} not found: run calibration.py. Using an uncalibrated simulator.")
        return {}
    cal = json.loads(CALIBRATION_PATH.read_text())
    return {"tilt_mu": cal["tilt_mu"], "tilt_sigma": cal["tilt_sigma"]}


def build_X(ctx: Context, *, score, wickets, legal, striker_faced, dot_pct,
            names, over0, innings, target, venue_mult) -> pd.DataFrame:
    n = len(names)
    score = np.asarray(score, dtype=float)
    legal = np.broadcast_to(np.asarray(legal, dtype=float), (n,))
    crr = np.where(legal > 0, score / np.maximum(legal, 1) * 6, np.nan)
    if innings == 2:
        balls_left = TOTAL_BALLS - legal
        rrr = np.where(balls_left > 0,
                       np.minimum((target - score) / np.maximum(balls_left, 1) * 6, RRR_CAP), np.nan)
    else:
        rrr = np.full(n, np.nan)
    dot = np.where(legal >= 12, dot_pct, np.nan)

    b = ctx.bowler_index.get_indexer(np.asarray(names))
    assert (b >= 0).all(), f"unknown bowler(s): {set(np.asarray(names)[b < 0])}"
    ph = np.broadcast_to(phase_index(over0), (n,))
    sf = np.asarray(striker_faced, dtype=float)

    return pd.DataFrame({
        "current_run_rate": crr,
        "required_run_rate": rrr,
        "rolling_12_ball_dot_pct": dot,
        "striker_balls_faced": sf,
        "is_new_batter": (sf < 6).astype(int),
        "legal_balls_before": legal,
        "wickets_fallen": np.asarray(wickets, dtype=float),
        "striker_adjusted_strike_rate": ctx.league_sr,
        "bowler_phase_adj_economy": ctx.phase_econ[b, ph],
        "bowler_phase_wicket_rate": ctx.phase_wkt[b, ph],
        "innings": innings,
        "venue_multiplier": venue_mult,
    })[FEATURES]


# ---------------------------------------------------------------- expected-value engine

def start_state(ctx: Context, innings: int, over0: int, n: int) -> dict:
    """Typical state at the start of `over0`, repeated n times."""
    if over0 == 0:
        return {"score": np.zeros(n), "wickets": np.zeros(n), "legal": 0,
                "sf": np.zeros(n), "nsf": np.zeros(n), "window": np.full((n, 12), np.nan)}
    t = ctx.typical[innings].loc[over0]
    # Before 12 legal balls there's no dot pct; leave the window empty (NaN)
    # so only balls projected from here on count once it fills.
    dot = np.nan if np.isnan(t["dot_pct"]) else t["dot_pct"] / 100
    return {"score": np.full(n, t["score"]), "wickets": np.full(n, t["wickets"]), "legal": 6 * over0,
            "sf": np.full(n, t["faced"]), "nsf": np.full(n, t["faced"]),
            "window": np.full((n, 12), dot)}


def take(state: dict, idx: np.ndarray) -> dict:
    return {k: (v if k == "legal" else v[idx]) for k, v in state.items()}


def expected_over(ctx: Context, state: dict, names, over0: int, innings: int,
                  target: float, venue_mult: float):
    """Project one over in expectation. Returns (new_state, exp_runs, exp_wickets)."""
    s = {k: (v if k == "legal" else v.copy()) for k, v in state.items()}
    n = len(names)
    exp_runs = np.zeros(n)
    exp_wkts = np.zeros(n)
    legal_runs = np.where(ctx.is_legal, ctx.runs, 0.0)
    for _ in range(6):
        dot_pct = 100 * np.nanmean(s["window"], axis=1) if s["legal"] >= 12 else np.full(n, np.nan)
        X = build_X(ctx, score=s["score"], wickets=s["wickets"], legal=s["legal"],
                    striker_faced=s["sf"], dot_pct=dot_pct, names=names, over0=over0,
                    innings=innings, target=target, venue_mult=venue_mult)
        p = tilt(ctx, ctx.model.predict_proba(X), ctx.tilt_mu)
        pe = p[:, ctx.i_extra]
        pl = 1 - pe + SM_EPS
        # Per legal ball: legal outcomes renormalised, plus expected wides before it.
        runs = (p @ legal_runs) / pl + pe / pl
        pw = p[:, ctx.i_wicket] / pl
        pdot = (p[:, ctx.i_zero] + p[:, ctx.i_wicket]) / pl
        p_odd = (p[:, ctx.classes.index("1")] + p[:, ctx.classes.index("3")]) / pl

        s["score"] = s["score"] + runs
        s["wickets"] = s["wickets"] + pw
        exp_runs += runs
        exp_wkts += pw
        s["window"] = np.concatenate([s["window"][:, 1:], pdot[:, None]], axis=1)
        sf = (s["sf"] + 1) * (1 - pw)          # striker out -> new batter at 0
        nsf = s["nsf"]
        s["sf"] = (1 - p_odd) * sf + p_odd * nsf
        s["nsf"] = (1 - p_odd) * nsf + p_odd * sf
        s["legal"] += 1
    s["sf"], s["nsf"] = s["nsf"], s["sf"]       # change ends
    return s, exp_runs, exp_wkts


# ---------------------------------------------------------------- Monte Carlo engine

def simulate_innings(ctx: Context, schedules, innings: int, target: float | None,
                     venue_mult: float, n_sims: int, seed: int, start: dict | None = None) -> dict:
    """Simulate each 20-over schedule n_sims times.

    schedules: one schedule (list of 20 names) or a list of them. Returns arrays
    of shape (n_schedules, n_sims), squeezed to (n_sims,) for a single schedule.
    Simulation i of every schedule uses the same random-number stream (seed).

    start (optional): begin mid-innings instead of at ball 1, e.g.
      {"score": 182, "wickets": 5, "legal": 108, "sf": 14, "nsf": 6, "dot_pct": 30}
    (legal = legal balls already bowled; sf/nsf = balls faced by striker and
    non-striker; dot_pct = % dots in the last 12 legal balls). Overs before
    the start are never read, so the schedule can hold anything there.
    Each value may also be an array of length n_sims (one state per
    simulation), and "target" / "venue_mult" may be given per simulation."""
    single = isinstance(schedules[0], str)
    sched = np.array([schedules] if single else schedules)
    assert sched.ndim == 2 and sched.shape[1] == 20
    rng = np.random.default_rng(seed)
    u_all = rng.random((n_sims, MAX_DELIVERIES))
    theta_all = ctx.tilt_mu + ctx.tilt_sigma * rng.standard_normal(n_sims)
    per_chunk = max(1, SIM_CHUNK_ROWS // n_sims)
    parts = [_simulate_chunk(ctx, sched[i:i + per_chunk], u_all, theta_all, innings, target, venue_mult, start)
             for i in range(0, len(sched), per_chunk)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return {k: v[0] for k, v in out.items()} if single else out


def with_bowler(ctx: Context, name: str, econ, wkt) -> Context:
    """A copy of ctx with an extra (e.g. synthetic) bowler: econ / wkt = 3 phase values."""
    from dataclasses import replace
    if name in ctx.bowler_index:
        i = ctx.bowler_index.get_loc(name)
        pe, pw = ctx.phase_econ.copy(), ctx.phase_wkt.copy()
        pe[i], pw[i] = econ, wkt
        return replace(ctx, phase_econ=pe, phase_wkt=pw)
    return replace(ctx, bowler_index=ctx.bowler_index.append(pd.Index([name])),
                   phase_econ=np.vstack([ctx.phase_econ, econ]), phase_wkt=np.vstack([ctx.phase_wkt, wkt]))


def _simulate_chunk(ctx, sched, u_all, theta_all, innings, target, venue_mult, start=None) -> dict:
    k, n_sims = len(sched), len(u_all)
    n = k * n_sims
    sched_of = np.repeat(np.arange(k), n_sims)      # row -> schedule
    sim_of = np.tile(np.arange(n_sims), k)          # row -> simulation number
    score = np.zeros(n)
    wickets = np.zeros(n, dtype=int)
    legal = np.zeros(n, dtype=int)
    deliv = np.zeros(n, dtype=int)
    sf = np.zeros(n)
    nsf = np.zeros(n)
    window = np.zeros((n, 12), dtype=bool)
    tgt = np.full(n, np.inf if target is None else target, dtype=float)
    vm = np.full(n, venue_mult, dtype=float)
    if start is not None:
        # Scalars apply to every simulation; arrays of length n_sims give each
        # simulation its own state (repeated for every schedule).
        def fill(x):
            x = np.asarray(x, dtype=float)
            return np.tile(x, k) if x.ndim else x
        score[:] = fill(start["score"])
        wickets[:] = fill(start["wickets"])
        legal[:] = fill(start["legal"])
        sf[:] = fill(start.get("sf", 0))
        nsf[:] = fill(start.get("nsf", 0))
        if "target" in start:
            tgt[:] = fill(start["target"])
        if "venue_mult" in start:
            vm[:] = fill(start["venue_mult"])
        n_dots = np.rint(12 * np.broadcast_to(fill(start.get("dot_pct", 0)), (n,)) / 100).astype(int)
        window[:] = np.arange(12)[None, :] >= 12 - n_dots[:, None]

    while True:
        active = (legal < TOTAL_BALLS) & (wickets < 10) & (score < tgt)
        if not active.any():
            break
        idx = np.flatnonzero(active)
        over0 = legal[idx] // 6
        names = sched[sched_of[idx], over0]
        X = build_X(ctx, score=score[idx], wickets=wickets[idx], legal=legal[idx],
                    striker_faced=sf[idx], dot_pct=100 * window[idx].mean(axis=1),
                    names=names, over0=over0, innings=innings, target=tgt[idx], venue_mult=vm[idx])
        p = tilt(ctx, ctx.model.predict_proba(X), theta_all[sim_of[idx]])
        u = u_all[sim_of[idx], np.minimum(deliv[idx], MAX_DELIVERIES - 1)][:, None]
        out = (p.cumsum(axis=1) < u).sum(axis=1).clip(max=len(ctx.classes) - 1)

        runs = ctx.runs[out]
        is_legal = ctx.is_legal[out]
        is_wkt = out == ctx.i_wicket
        score[idx] += runs
        wickets[idx] += is_wkt
        deliv[idx] += 1
        sf[idx] += is_legal
        li = idx[is_legal]
        window[li] = np.roll(window[li], -1, axis=1)
        window[li, -1] = runs[is_legal] == 0
        legal[idx] += is_legal
        sf[idx[is_wkt]] = 0

        swap = is_legal & np.isin(runs, [1, 3])
        swap ^= is_legal & (legal[idx] % 6 == 0)
        si = idx[swap]
        sf[si], nsf[si] = nsf[si], sf[si].copy()

    shape = (k, n_sims)
    return {"runs": score.reshape(shape), "wickets": wickets.reshape(shape), "balls": legal.reshape(shape)}


# ---------------------------------------------------------------- win probability

def chase_success_model() -> LogisticRegression:
    """P(chase succeeds | target), fit on all full-length 2023-2026 chases."""
    df = pd.read_parquet(DATA_PATH, columns=["match_id", "innings", "total_runs", "target", "is_rain_shortened"])
    chases = df[(df["innings"] == 2) & ~df["is_rain_shortened"]].groupby("match_id").agg(
        runs=("total_runs", "sum"), target=("target", "first"))
    y = (chases["runs"] >= chases["target"]).astype(int)
    return LogisticRegression().fit(chases[["target"]].to_numpy(dtype=float), y)


def bowling_win_value(runs: np.ndarray, innings: int, target, chase_model) -> np.ndarray:
    """Per simulated innings, the bowling side's win value (1 win, 0.5 tie, 0 loss).
    Innings 1: 1 - P(a league-average side chases runs + 1)."""
    runs = np.asarray(runs, dtype=float)
    if innings == 1:
        p = chase_model.predict_proba(runs.reshape(-1, 1) + 1)[:, 1].reshape(runs.shape)
        return 1 - p
    return np.where(runs >= target, 0.0, np.where(runs == target - 1, 0.5, 1.0))
