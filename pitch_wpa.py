"""Pitch numbers: Sensible captain baselines vs the optimal engine.

Scenario: RR defending 200 (the chasing side needs 200) at Sawai Mansingh
Stadium, Jaipur. Standard IPL rules (Rule A, no consecutive overs). RR's top 5
by 2026 overs, 4 overs each. Win probability from the calibrated simulator.

Plans compared
1) Captain's plan (data-led): the template "pace in the powerplay, spin in the
   middle, best pace at the death", filled with the data:
   - new-ball pair = the two pacers with the best powerplay economy,
   - overs 7-14 = the two middle-overs spinners alternating,
   - the best death pacer (lowest death economy) bowls 17 and 20.
2) Captain's plan (spearhead): same, but the spearhead (most RR overs in
   2026) takes the new ball and bowls 17 and 19 - the most common way a
   captain uses a strike bowler.
3) Best conventional plan: the engine searched for the best plan that still
   obeys the conventional roles (pacers only in overs 1-6 and 15-20,
   spinners only in overs 7-15).
4) Optimal engine: unrestricted search.

WPA (win probability added) = engine win % - baseline win %, from N_FINAL
innings per plan on a fresh seed, with the same random numbers for every plan
(so the difference has a tight interval).
"""

import numpy as np
import pandas as pd

from match_engine import chase_success_model, load_context
from rr_optimizer import (BOWLERS, DEFEND_TARGET, FINAL_SEED, N_FINAL, N_OVERS, ROLES, SHORT, VENUE,
                          check_schedule, fmt_schedule, optimise, paired_diff, win_prob)
from rr_roster import MIDDLE, PACE, rr_overs_2026

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

INNINGS = 2


def phase_stat(ctx, name: str, phase: str) -> float:
    return float(ctx.bowler_phase.loc[(name, phase), "bowler_phase_adj_economy"])


def captain_plans(ctx) -> dict[str, list[str]]:
    pace = [b for b in BOWLERS if ROLES[b] == PACE]
    spin = [b for b in BOWLERS if ROLES[b] == MIDDLE]
    assert len(pace) == 3 and len(spin) == 2, f"template needs 3 pacers + 2 spinners, got {ROLES}"

    by_pp = sorted(pace, key=lambda b: phase_stat(ctx, b, "PP"))
    by_death = sorted(pace, key=lambda b: phase_stat(ctx, b, "Death"))
    s1, s2 = sorted(spin, key=lambda b: phase_stat(ctx, b, "Mid"))
    middle = [s1, s2] * 4                               # overs 7-14

    # Data-led: new-ball pair n1/n2 (best PP economy), third pacer x;
    # best death pacer d1 bowls 17 and 20.
    n1, n2, x = by_pp
    d1, d2, d3 = by_death
    plans = {}
    plans["Captain (data-led)"] = _fill(pp=[n1, n2, n1, x, n2, x], middle=middle,
                                        death_slots={d1: [17, 20]}, pace=pace)

    # Spearhead: most RR overs in 2026 opens and bowls 17 and 19.
    overs = rr_overs_2026()
    spear = max(pace, key=lambda b: overs.get(b, 0))
    others = [b for b in by_pp if b != spear]
    plans["Captain (spearhead)"] = _fill(pp=[spear, others[0], spear, others[1], others[0], others[1]],
                                         middle=middle, death_slots={spear: [17, 19]}, pace=pace)
    return plans


def _fill(pp: list[str], middle: list[str], death_slots: dict, pace: list[str]) -> list[str]:
    """Overs 1-14 as given; overs 15-20 give each pacer his remaining overs,
    with fixed slots honoured and no bowler in consecutive overs."""
    sched = pp + middle + [None] * 6
    for b, slots in death_slots.items():
        for o in slots:
            sched[o - 1] = b
    left = {b: 4 - sched.count(b) for b in pace}

    def place(o: int) -> bool:
        if o == N_OVERS:
            return all(v == 0 for v in left.values())
        if sched[o] is not None:
            return sched[o] != sched[o - 1] and place(o + 1)
        for b in sorted(pace, key=lambda b: -left[b]):
            if left[b] and b != sched[o - 1] and (o + 1 == N_OVERS or sched[o + 1] != b):
                sched[o], left[b] = b, left[b] - 1
                if place(o + 1):
                    return True
                sched[o], left[b] = None, left[b] + 1
        return False

    assert place(14), "could not complete the captain's template"
    return sched


def conventional_mask() -> np.ndarray:
    allowed = np.zeros((len(BOWLERS), N_OVERS), dtype=bool)
    for i, b in enumerate(BOWLERS):
        if ROLES[b] == PACE:
            allowed[i, list(range(0, 6)) + list(range(14, 20))] = True
        else:
            allowed[i, 6:15] = True
    return allowed


def death_summary(schedule: list[str]) -> str:
    death = schedule[15:]
    return ", ".join(f"{SHORT[b]} x{death.count(b)}" for b in dict.fromkeys(death))


def main() -> None:
    ctx = load_context()
    venue_mult = float(ctx.venue_multiplier[VENUE])
    chase_model = chase_success_model()

    plans = captain_plans(ctx)
    conv = optimise(ctx, "A", INNINGS, venue_mult, DEFEND_TARGET, chase_model, conventional_mask())
    plans["Best conventional (engine)"] = conv["schedule"]
    opt = optimise(ctx, "A", INNINGS, venue_mult, DEFEND_TARGET, chase_model)
    plans["OPTIMAL ENGINE"] = opt["schedule"]
    for name, s in plans.items():
        check_schedule(s, "A", conventional_mask() if name.startswith(("Captain", "Best conv")) else None)

    final = win_prob(ctx, list(plans.values()), INNINGS, DEFEND_TARGET, venue_mult, chase_model,
                     N_FINAL, FINAL_SEED)
    names = list(plans)
    i_opt = names.index("OPTIMAL ENGINE")

    print("=" * 112)
    print(f"SENSIBLE BASELINE vs OPTIMAL ENGINE - RR defending {DEFEND_TARGET} at {VENUE}")
    print("Bowlers: " + ", ".join(f"{b} ({SHORT[b]}, {ROLES[b]})" for b in BOWLERS))
    print(f"Rule A (standard). {N_FINAL:,} simulated chases per plan, same random numbers for every plan, "
          f"fresh seed (not the one used to pick the plans).")
    print(f"Search: {opt['n_candidates']} candidate plans (unrestricted), "
          f"{conv['n_candidates']} (conventional roles), each screened by simulation.")
    print("=" * 112)
    for name, s in plans.items():
        print(f"\n{name}\n  {fmt_schedule(s)}\n  death overs 16-20: {death_summary(s)}")

    rows = {}
    for i, name in enumerate(names):
        row = {
            "RR win %": 100 * final["win"][i].mean(),
            "avg runs conceded": final["runs"][i].mean(),
            "avg wickets": final["wickets"][i].mean(),
            "chase all out %": 100 * (final["wickets"][i] >= 10).mean(),
        }
        if i != i_opt:
            dw, hw = paired_diff(final["win"][i], final["win"][i_opt])
            dr, hr = paired_diff(final["runs"][i], final["runs"][i_opt])
            row["WPA of engine (pts)"] = f"{100 * dw:+.2f} +/- {100 * hw:.2f}"
            row["runs saved by engine"] = f"{-dr:+.2f} +/- {hr:.2f}"
        rows[name] = row
    table = pd.DataFrame(rows).T
    print("\n" + table.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\n(+/- = 95% interval of the paired difference. WPA = optimal engine win % minus that plan's win %.)")

    print("\nEngine shortlist (selection-seed win %, top 5): how flat is the optimum?")
    for s, w in sorted(opt["shortlist"], key=lambda t: -t[1])[:5]:
        print(f"  {100 * w:5.2f}%  {fmt_schedule(s)}")


if __name__ == "__main__":
    main()
