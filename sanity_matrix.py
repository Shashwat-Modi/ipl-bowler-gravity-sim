"""Step 3: Sanity-check matrix (validation gate before optimizing).

For each of RR's 5 core bowlers (top 5 by 2026 overs, roles from rr_roster.py), the retrained model's expected runs for a full
over and wicket probability per ball, in over 3 (PP), over 10 (Middle) and
over 19 (Death). Match state = the league-average innings-1 state at the start
of that over (from real matches). Neutral venue.

Gate checks:
- Over 19: every pacer concedes fewer expected runs than every spinner.
- Over 10: every spinner concedes fewer expected runs than every pacer.
"""

import numpy as np
import pandas as pd

from match_engine import expected_over, load_context, start_state
from rr_roster import MIDDLE, PACE, core_bowlers, roles

_ROLES = roles(core_bowlers())
PACERS = [b for b, r in _ROLES.items() if r == PACE]
SPINNERS = [b for b, r in _ROLES.items() if r == MIDDLE]
BOWLERS = PACERS + SPINNERS
OVERS = {"Over 3 (PP)": 2, "Over 10 (Mid)": 9, "Over 19 (Death)": 18}


def gate(table: pd.DataFrame, col: str, better: list[str], worse: list[str]) -> list[str]:
    fails = []
    for b in better:
        for w in worse:
            if not table.loc[b, col] < table.loc[w, col]:
                fails.append(f"{b} ({table.loc[b, col]:.2f}) not below {w} ({table.loc[w, col]:.2f})")
    return fails


def main() -> None:
    ctx = load_context()
    runs, wkts = {}, {}
    for label, over0 in OVERS.items():
        state = start_state(ctx, 1, over0, len(BOWLERS))
        _, r, w = expected_over(ctx, state, BOWLERS, over0, innings=1, target=None, venue_mult=1.0)
        runs[label] = r
        wkts[label] = 100 * w / 6

    runs_t = pd.DataFrame(runs, index=BOWLERS)
    wkt_t = pd.DataFrame(wkts, index=BOWLERS)
    combined = pd.concat({"Expected runs (over)": runs_t, "Wicket prob per ball %": wkt_t}, axis=1)
    combined.index = [f"{b} ({'pacer' if b in PACERS else 'spinner'})" for b in BOWLERS]

    print("=" * 110)
    print("STEP 3: Sanity-check matrix (innings 1, league-average match state, neutral venue)")
    print("=" * 110)
    for label, over0 in OVERS.items():
        t = ctx.typical[1].loc[over0]
        print(f"  {label:<16} starts at {t['score']:.0f}/{t['wickets']:.1f} "
              f"(avg of {int(t['innings_count'])} real innings)")
    print()
    print(combined.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\nGate checks (expected runs, lower is better):")
    results = {
        "Over 19: pacers beat spinners": gate(runs_t, "Over 19 (Death)", PACERS, SPINNERS),
        "Over 10: spinners beat pacers": gate(runs_t, "Over 10 (Mid)", SPINNERS, PACERS),
    }
    for name, fails in results.items():
        print(f"  [{'PASS' if not fails else 'FAIL'}] {name}")
        for f in fails:
            print(f"         - {f}")

    means = runs_t.groupby(np.where(runs_t.index.isin(PACERS), "pacers", "spinners")).mean()
    print("\nGroup averages (expected runs per over):")
    print(means.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
