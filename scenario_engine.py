"""Scenario tests: when would a consecutive-over card be worth playing?

The earlier tests compared fixed 20-over plans. Here the rule is a REACTIVE
card, played from a specific match state, defending a target of 200 (innings 2).

1) Leverage map: how many win-probability points one run is worth at the start
   of each over (typical chase state, league-average attack and batters).
   A bowler's edge in runs is only worth as much as the overs he bowls.

2) Death finish (start of over 19, 12 balls left): your best death bowler has
   2 overs left. Normal rules force someone else to bowl one of the last two;
   the card lets him bowl both.
   Card value = WP(best, best) - max(WP(best, other), WP(other, best)),
   by runs needed and wickets down, for two attacks:
     - Elite: JJ Bumrah's real death stats + a league-average bowler.
     - RR: RR's two best death bowlers by the ball model.

3) Momentum card: a bowler has just taken a wicket / bowled a tight over;
   the card keeps him on for the next over instead of his partner. The ball
   model has no hot hand, so its value is exactly the hot-hand effect fed in.
   That effect comes from real data (hot_hand.py): the point estimate and
   the most optimistic end of its 95% interval. Card value = WP(hot bowler
   now, partner next) - WP(partner now, bowler next at his usual level).

All runs: structured ball model, calibrated simulator, common random numbers,
N_SIMS chases per plan. Win value: 1 / 0.5 for a tie / 0 for the defending side.
"""

import numpy as np
import pandas as pd

import hot_hand as hh
from match_engine import (LEAGUE_AVG, MODEL_KIND, bowling_win_value, expected_over, load_context,
                          simulate_innings, with_bowler)
from rr_optimizer import BOWLERS, VENUE
from rr_roster import short_codes

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

TARGET = 200
N_SIMS = 20_000
N_LEVERAGE = 10_000
SEED = SM_SEED + 300
RUNS_NEEDED = [8, 12, 16, 20, 24, 28, 32]
WICKETS_DOWN = [3, 6, 8]
LEVERAGE_STEP = 3          # WP(score - step) vs WP(score + step)
MOMENTUM_OVERS = [9, 13, 17]   # 1-based over in which the card would be played
ELITE = "JJ Bumrah"


def typical(ctx, over0: int) -> dict:
    t = ctx.typical[2].loc[over0]
    return {"score": float(t["score"]), "wickets": int(round(t["wickets"])), "legal": 6 * over0,
            "sf": float(t["faced"]), "nsf": float(t["faced"]) / 2,
            "dot_pct": 0.0 if np.isnan(t["dot_pct"]) else float(t["dot_pct"])}


def win(ctx, schedules, start, venue_mult, n=N_SIMS, seed=SEED) -> np.ndarray:
    out = simulate_innings(ctx, schedules, 2, TARGET, venue_mult, n, seed, start=start)
    return bowling_win_value(out["runs"], 2, TARGET, None)


def plan(tail: list[str], over0: int) -> list[str]:
    """20-over schedule: league average up to over0, then `tail`, then league average."""
    s = [LEAGUE_AVG] * 20
    s[over0:over0 + len(tail)] = tail
    return s


# ------------------------------------------------------------------ 1) leverage

def leverage(ctx, venue_mult) -> pd.DataFrame:
    rows = []
    for over0 in range(1, 20):
        st = typical(ctx, over0)
        lo, hi = dict(st, score=st["score"] - LEVERAGE_STEP), dict(st, score=st["score"] + LEVERAGE_STEP)
        sched = [plan([], 0)]
        w_lo = win(ctx, sched, lo, venue_mult, N_LEVERAGE)[0]
        w_hi = win(ctx, sched, hi, venue_mult, N_LEVERAGE)[0]
        d = (w_lo - w_hi) / (2 * LEVERAGE_STEP)
        rows.append({"over": over0 + 1, "score": st["score"], "wkts": st["wickets"], "defend %": 100 * w_lo.mean() / 2
                     + 100 * w_hi.mean() / 2, "win pts per run": 100 * d.mean(),
                     "ci": 196 * d.std(ddof=1) / np.sqrt(len(d))})
    return pd.DataFrame(rows).set_index("over")


# ------------------------------------------------------------------ 2) death finish

def death_runs(ctx, name: str, venue_mult) -> float:
    st = typical(ctx, 19)
    s = {"score": np.full(1, st["score"]), "wickets": np.full(1, st["wickets"]), "legal": 114,
         "sf": np.full(1, st["sf"]), "nsf": np.full(1, st["nsf"]), "window": np.full((1, 12), st["dot_pct"] / 100)}
    return float(expected_over(ctx, s, [name], 19, 2, TARGET, venue_mult)[1][0])


def death_finish(ctx, best: str, other: str, venue_mult) -> pd.DataFrame:
    base = typical(ctx, 18)
    scheds = [plan([best, best], 18), plan([best, other], 18), plan([other, best], 18)]
    rows = []
    for w in WICKETS_DOWN:
        for r in RUNS_NEEDED:
            st = dict(base, score=TARGET - r, wickets=w)
            v = win(ctx, scheds, st, venue_mult)
            normal = 1 + int(v[2].mean() > v[1].mean())
            d = v[0] - v[normal]
            rows.append({"wkts down": w, "runs needed": r, "defend % (card)": 100 * v[0].mean(),
                         "defend % (best normal)": 100 * v[normal].mean(),
                         "best normal order": "best bowls 19th" if normal == 1 else "best bowls 20th",
                         "card value (pts)": 100 * d.mean(), "ci": 196 * d.std(ddof=1) / np.sqrt(len(d))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3) momentum

def hot_effects() -> pd.DataFrame:
    """Next-over run effects from real data (hot_hand.py), point estimate and optimistic bound."""
    m = hh.next_over_pairs(hh.over_table(hh.load()))
    rows = [r for r in hh.momentum(m) if r["unit"] == "runs"]
    return pd.DataFrame([{"trigger": r["test"].split("'")[1], "estimate": r["effect"], "optimistic": r["ci_lo"]}
                         for r in rows])


def econ_for_delta(ctx, over0: int, delta_runs: float, venue_mult) -> np.ndarray:
    """League-average phase economies, shifted in over0's phase so that over costs delta_runs more."""
    i = ctx.bowler_index.get_loc(LEAGUE_AVG)
    st = typical(ctx, over0)
    s = {"score": np.full(1, st["score"]), "wickets": np.full(1, st["wickets"]), "legal": 6 * over0,
         "sf": np.full(1, st["sf"]), "nsf": np.full(1, st["nsf"]), "window": np.full((1, 12), st["dot_pct"] / 100)}
    base = float(expected_over(ctx, s, [LEAGUE_AVG], over0, 2, TARGET, venue_mult)[1][0])
    ph = 0 if over0 <= 5 else (1 if over0 <= 14 else 2)
    lo, hi = -15.0, 15.0
    for _ in range(40):
        mid = (lo + hi) / 2
        e = ctx.phase_econ[i].copy()
        e[ph] += mid
        c = with_bowler(ctx, "HOT", e, ctx.phase_wkt[i])
        r = float(expected_over(c, s, ["HOT"], over0, 2, TARGET, venue_mult)[1][0])
        lo, hi = (mid, hi) if r - base < delta_runs else (lo, mid)
    e = ctx.phase_econ[i].copy()
    e[ph] += (lo + hi) / 2
    return e


def momentum(ctx, effects: pd.DataFrame, venue_mult) -> pd.DataFrame:
    i = ctx.bowler_index.get_loc(LEAGUE_AVG)
    rows = []
    for over1 in MOMENTUM_OVERS:
        over0 = over1 - 1
        st = typical(ctx, over0)
        for _, e in effects.iterrows():
            for kind in ("estimate", "optimistic"):
                delta = float(e[kind])
                c = with_bowler(ctx, "HOT", econ_for_delta(ctx, over0, delta, venue_mult), ctx.phase_wkt[i])
                # Card: HOT now, partner next. No card: partner now, bowler (usual level) next.
                v = win(c, [plan(["HOT", LEAGUE_AVG], over0), plan([LEAGUE_AVG, LEAGUE_AVG], over0)], st, venue_mult)
                d = v[0] - v[1]
                rows.append({"card in over": over1, "trigger": e["trigger"], "hot-hand runs": kind,
                             "runs effect": delta, "card value (pts)": 100 * d.mean(),
                             "ci": 196 * d.std(ddof=1) / np.sqrt(len(d))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main() -> None:
    ctx = load_context()
    venue_mult = float(ctx.venue_multiplier[VENUE])
    short = short_codes(BOWLERS)
    rr_death = sorted(BOWLERS, key=lambda b: death_runs(ctx, b, venue_mult))
    print("=" * 112)
    print(f"SCENARIO TESTS - defending {TARGET}, {VENUE}, ball model: {MODEL_KIND}, {N_SIMS:,} chases per plan")
    print("=" * 112)

    print(f"\n1) LEVERAGE - win-probability points per run conceded, by over (typical chase of {TARGET}, "
          f"league-average attack; {N_LEVERAGE:,} sims)")
    lev = leverage(ctx, venue_mult)
    print(lev.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\nModel's expected runs in the 20th over (typical chase state):")
    for b in [ELITE, LEAGUE_AVG] + rr_death:
        print(f"  {b:<22} {death_runs(ctx, b, venue_mult):.2f}")

    attacks = {f"Elite: {ELITE} + league average": (ELITE, LEAGUE_AVG),
               f"RR: {short[rr_death[0]]} + {short[rr_death[1]]} (model's best two at the death)": (rr_death[0], rr_death[1])}
    print("\n2) DEATH FINISH - start of over 19; the best bowler has 2 overs left. Card value = both overs to him")
    print("   vs the better of the two legal orders. Points of defend probability (95% CI about +/- the 'ci' column).")
    for name, (best, other) in attacks.items():
        t = death_finish(ctx, best, other, venue_mult)
        print(f"\n  {name}")
        piv = t.pivot(index="runs needed", columns="wkts down", values="card value (pts)")
        piv.columns = [f"{w} down" for w in piv.columns]
        base = t.pivot(index="runs needed", columns="wkts down", values="defend % (best normal)")
        base.columns = [f"defend % {w} down" for w in base.columns]
        print("  " + pd.concat([piv, base], axis=1).to_string(float_format=lambda x: f"{x:.2f}").replace("\n", "\n  "))
        print(f"  max card value {t['card value (pts)'].max():+.2f} pts; typical 95% half-width {t['ci'].mean():.2f}")

    print("\n3) MOMENTUM CARD - keep the bowler on for the next over after a trigger over")
    print("   Hot-hand effect on his next over's runs, from real data (hot_hand.py):")
    eff = hot_effects()
    print("  " + eff.to_string(index=False, float_format=lambda x: f"{x:+.3f}").replace("\n", "\n  "))
    mo = momentum(ctx, eff, venue_mult)
    piv = mo.pivot_table(index=["trigger", "hot-hand runs"], columns="card in over", values="card value (pts)")
    piv.columns = [f"over {c}" for c in piv.columns]
    print("\n   Card value in win points (estimate = data's best guess; optimistic = most favourable end of its 95% CI):")
    print("  " + piv.to_string(float_format=lambda x: f"{x:+.2f}").replace("\n", "\n  "))
    print(f"   typical 95% half-width {mo['ci'].mean():.2f} pts")


if __name__ == "__main__":
    main()
