"""RR 20-over bowling optimizer at Sawai Mansingh Stadium, Jaipur.

Bowlers: RR's top 5 by 2026 overs (rr_roster.py), 4 overs each, so every
bowler bowls exactly 4 of the 20 overs.

Rules
- A (standard IPL): no bowler bowls two overs in a row.
- B (consecutive-over rule): one bowler may bowl two overs in a row (12
  consecutive balls) at most once per innings. Three in a row is never allowed.
Optional role constraints (`allowed`, bowler x over) restrict who may bowl
which over - used for the "conventional captain" baseline in pitch_wpa.py.

Objective: the bowling side's WIN PROBABILITY, chosen by simulation.
1) Candidate generation: beam search with dynamic-programming merging
   (width 200). A node = overs left per bowler + last bowler + pair used;
   the 3 cheapest plans per node are kept (pure 1-per-node merging collapses
   the final beam to a handful of plans).
   Overs are projected in expectation (match_engine.expected_over); nodes are
   ranked by expected (runs - lambda x wickets) so far plus an optimistic
   assignment bound for the rest. Run for several wicket values lambda, since
   the run-minimising plan isn't always the win-maximising one. The final beams
   are pooled into one candidate set.
2) Selection: every candidate is simulated ball by ball (common random
   numbers), the best SHORTLIST are re-simulated with more innings, and the
   one with the highest win probability is picked.
3) Reporting: the chosen plans are re-simulated on a FRESH seed (N_FINAL) so
   the reported numbers don't carry the selection's luck (winner's curse).

Win value: innings 2 - 1 if the chase falls short, 0.5 for a tie.
Innings 1 - 1 - P(a league-average side chases RR's total + 1), from a
logistic fit on all full-length 2023-2026 chases.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from match_engine import (bowling_win_value, chase_success_model, expected_over, load_context,
                          simulate_innings, start_state, take)
from rr_roster import core_bowlers, roles, short_codes

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

MAX_OVERS = 4
N_OVERS = 20
BEAM_WIDTH = 200
VENUE = "Sawai Mansingh Stadium, Jaipur"
DEFEND_TARGET = 200
LAMBDAS = (0.0, 6.0, 12.0)    # runs a wicket is worth in the search ranking
K_PER_KEY = 3                 # plans kept per merged search state
KEEP_PER_LAMBDA = 100
N_SCREEN = 300
SHORTLIST = 12
N_SHORTLIST = 4000
N_FINAL = 20_000
SCREEN_SEED, SHORTLIST_SEED, FINAL_SEED = SM_SEED, SM_SEED + 1, SM_SEED + 2  # distinct streams

BOWLERS = core_bowlers()
ROLES = roles(BOWLERS)
SHORT = short_codes(BOWLERS)
BIG = 1e6


# ---------------------------------------------------------------- rules

def all_allowed() -> np.ndarray:
    return np.ones((len(BOWLERS), N_OVERS), dtype=bool)


def make_feasibility(allowed: np.ndarray):
    allowed_t = tuple(map(tuple, allowed))

    @lru_cache(maxsize=None)
    def can_finish(remaining: tuple, last: int, pair_available: bool, next_over: int) -> bool:
        """Can the remaining overs be ordered legally from next_over on?"""
        if next_over == N_OVERS:
            return sum(remaining) == 0
        for b, r in enumerate(remaining):
            if r == 0 or not allowed_t[b][next_over]:
                continue
            repeat = b == last
            if repeat and not pair_available:
                continue
            nxt = remaining[:b] + (r - 1,) + remaining[b + 1:]
            if can_finish(nxt, b, pair_available and not repeat, next_over + 1):
                return True
        return False
    return can_finish


def check_schedule(schedule: list[str], rule: str, allowed: np.ndarray | None = None) -> None:
    assert len(schedule) == N_OVERS, f"{len(schedule)} overs, expected {N_OVERS}"
    counts = pd.Series(schedule).value_counts()
    assert counts.max() <= MAX_OVERS, f"over quota broken: {counts.to_dict()}"
    assert set(counts.index) <= set(BOWLERS), "unknown bowler in schedule"
    pairs = sum(schedule[i] == schedule[i + 1] for i in range(N_OVERS - 1))
    triples = sum(schedule[i] == schedule[i + 1] == schedule[i + 2] for i in range(N_OVERS - 2))
    assert triples == 0, "a bowler bowled three overs in a row"
    if rule == "A":
        assert pairs == 0, f"Rule A broken: {pairs} consecutive pair(s)"
    else:
        assert pairs <= 1, f"Rule B broken: {pairs} consecutive pairs (max 1)"
    if allowed is not None:
        for o, b in enumerate(schedule):
            assert allowed[BOWLERS.index(b), o], f"{b} not allowed in over {o + 1}"


# ---------------------------------------------------------------- heuristic

def over_cost_table(ctx, innings: int, venue_mult: float, target, lam: float) -> np.ndarray:
    """Expected (runs - lam*wkts) for each bowler in each over from the typical state there."""
    table = np.zeros((len(BOWLERS), N_OVERS))
    for over0 in range(N_OVERS):
        st = start_state(ctx, innings, over0, len(BOWLERS))
        _, r, w = expected_over(ctx, st, BOWLERS, over0, innings, target, venue_mult)
        table[:, over0] = r - lam * w
    return table


def make_heuristic(cost: np.ndarray, allowed: np.ndarray):
    cost = np.where(allowed, cost, BIG)

    @lru_cache(maxsize=None)
    def h(remaining: tuple, next_over: int) -> float:
        overs = list(range(next_over, N_OVERS))
        if not overs:
            return 0.0
        rows = [b for b, r in enumerate(remaining) for _ in range(r)]
        sub = cost[np.ix_(rows, overs)]
        i, j = linear_sum_assignment(sub)
        return float(sub[i, j].sum())
    return h


# ---------------------------------------------------------------- beam search

def beam_search(ctx, rule: str, innings: int, venue_mult: float, target, lam: float,
                allowed: np.ndarray) -> list[dict]:
    """Final beam (best first) for objective runs - lam * wickets."""
    allow_pair = rule == "B"
    can_finish = make_feasibility(allowed)
    heuristic = make_heuristic(over_cost_table(ctx, innings, venue_mult, target, lam), allowed)
    nodes = [{"rem": (MAX_OVERS,) * len(BOWLERS), "last": -1, "pair_used": False,
              "g": 0.0, "runs": 0.0, "wkts": 0.0, "seq": [], "row": 0}]
    state = start_state(ctx, innings, 0, 1)

    for over0 in range(N_OVERS):
        cand, names, rows = [], [], []
        for node in nodes:
            for b in range(len(BOWLERS)):
                if node["rem"][b] == 0 or not allowed[b, over0]:
                    continue
                repeat = b == node["last"]
                if repeat and (not allow_pair or node["pair_used"]):
                    continue
                rem = node["rem"][:b] + (node["rem"][b] - 1,) + node["rem"][b + 1:]
                pair_used = node["pair_used"] or repeat
                if not can_finish(rem, b, allow_pair and not pair_used, over0 + 1):
                    continue
                cand.append((node, b, rem, pair_used))
                names.append(BOWLERS[b])
                rows.append(node["row"])
        assert cand, "no legal continuation: role constraints are infeasible"

        new_state, runs, wkts = expected_over(ctx, take(state, np.array(rows)), names,
                                              over0, innings, target, venue_mult)
        # Merge nodes with the same key, keeping the K_PER_KEY cheapest (not just
        # one) so the final beam holds many distinct plans for the simulation
        # to choose between. The last over isn't merged at all.
        k_keep = len(cand) if over0 == N_OVERS - 1 else K_PER_KEY
        best = {}
        for i, (node, b, rem, pair_used) in enumerate(cand):
            g = node["g"] + runs[i] - lam * wkts[i]
            best.setdefault((rem, b, pair_used), []).append(
                {"rem": rem, "last": b, "pair_used": pair_used, "g": g,
                 "runs": node["runs"] + runs[i], "wkts": node["wkts"] + wkts[i],
                 "seq": node["seq"] + [BOWLERS[b]], "src": i})
        merged = [n for group in best.values() for n in sorted(group, key=lambda n: n["g"])[:k_keep]]
        ranked = sorted(merged, key=lambda n: n["g"] + heuristic(n["rem"], over0 + 1))[:BEAM_WIDTH]
        state = take(new_state, np.array([n["src"] for n in ranked]))
        for row, n in enumerate(ranked):
            n["row"] = row
        nodes = ranked

    return sorted(nodes, key=lambda n: n["g"])


def candidates(ctx, rule, innings, venue_mult, target, allowed) -> list[list[str]]:
    pool = {}
    for lam in LAMBDAS:
        for n in beam_search(ctx, rule, innings, venue_mult, target, lam, allowed)[:KEEP_PER_LAMBDA]:
            pool.setdefault(tuple(n["seq"]), n)
    for seq in pool:
        check_schedule(list(seq), rule, allowed)
    return [list(s) for s in pool]


# ---------------------------------------------------------------- selection by simulation

def win_prob(ctx, schedules, innings, target, venue_mult, chase_model, n_sims, seed) -> dict:
    sim = simulate_innings(ctx, schedules, innings, target, venue_mult, n_sims, seed)
    sim["win"] = bowling_win_value(sim["runs"], innings, target, chase_model)
    return sim


def optimise(ctx, rule: str, innings: int, venue_mult: float, target, chase_model,
             allowed: np.ndarray | None = None) -> dict:
    """Best schedule by simulated win probability (selection seeds only)."""
    allowed = all_allowed() if allowed is None else allowed
    pool = candidates(ctx, rule, innings, venue_mult, target, allowed)
    screen = win_prob(ctx, pool, innings, target, venue_mult, chase_model, N_SCREEN, SCREEN_SEED)
    top = np.argsort(-screen["win"].mean(axis=1))[:SHORTLIST]
    short = [pool[i] for i in top]
    rescreen = win_prob(ctx, short, innings, target, venue_mult, chase_model, N_SHORTLIST, SHORTLIST_SEED)
    best = int(np.argmax(rescreen["win"].mean(axis=1)))
    schedule = short[best]
    check_schedule(schedule, rule, allowed)
    return {"schedule": schedule, "n_candidates": len(pool),
            "shortlist": [(s, w) for s, w in zip(short, rescreen["win"].mean(axis=1))]}


# ---------------------------------------------------------------- reporting

def fmt_schedule(schedule: list[str]) -> str:
    out = []
    for i, b in enumerate(schedule):
        tag = SHORT[b] + ("*" if i > 0 and schedule[i - 1] == b else "")
        out.append(f"{i + 1}:{tag}")
    return " ".join(out)


def paired_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean of b - a and its 95% half-width (same random numbers in both)."""
    d = b - a
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main() -> None:
    ctx = load_context()
    venue_mult = float(ctx.venue_multiplier[VENUE])
    chase_model = chase_success_model()

    print("=" * 112)
    print(f"RR bowling optimizer, Rule A vs Rule B, at {VENUE} (venue multiplier {venue_mult:.3f})")
    print("Bowlers: " + ", ".join(f"{b} ({SHORT[b]}, {ROLES[b]})" for b in BOWLERS))
    print(f"Simulator calibration: mu {ctx.tilt_mu:+.4f}, sigma {ctx.tilt_sigma:.4f} | "
          f"final numbers from {N_FINAL:,} fresh simulations per plan")
    print("=" * 112)

    scenarios = {"Innings 1 (bowling first)": (1, None),
                 f"Innings 2 (defending {DEFEND_TARGET})": (2, DEFEND_TARGET)}
    for title, (innings, target) in scenarios.items():
        plans = {rule: optimise(ctx, rule, innings, venue_mult, target, chase_model)["schedule"]
                 for rule in ("A", "B")}
        final = win_prob(ctx, list(plans.values()), innings, target, venue_mult, chase_model, N_FINAL, FINAL_SEED)

        print(f"\n{title}")
        print("-" * 112)
        for i, (rule, sched) in enumerate(plans.items()):
            label = "Rule A (no consecutive overs)" if rule == "A" else "Rule B (one consecutive pair allowed)"
            print(f"{label}\n  {fmt_schedule(sched)}")
        print("  (* = second over of a consecutive pair)\n")
        table = pd.DataFrame({
            f"Rule {rule}": {
                "avg runs conceded": final["runs"][i].mean(),
                "runs 10th-90th pct": f"{np.percentile(final['runs'][i], 10):.0f}-{np.percentile(final['runs'][i], 90):.0f}",
                "avg wickets": final["wickets"][i].mean(),
                "RR win probability %": 100 * final["win"][i].mean(),
            } for i, rule in enumerate(plans)})
        print(table.to_string(float_format=lambda x: f"{x:.2f}"))
        dr, hr = paired_diff(final["runs"][0], final["runs"][1])
        dw, hw = paired_diff(final["win"][0], final["win"][1])
        print(f"\n  Rule B minus Rule A: {dr:+.2f} runs (+/- {hr:.2f}), "
              f"win probability {100 * dw:+.2f} points (+/- {100 * hw:.2f}), 95% intervals")
        if plans["A"] == plans["B"]:
            print("  The best Rule B plan doesn't use the consecutive pair: same as Rule A.")

    print("\nAll schedules passed the quota and consecutive-over assert checks.")


if __name__ == "__main__":
    main()
