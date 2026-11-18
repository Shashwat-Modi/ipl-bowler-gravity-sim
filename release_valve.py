"""Release-valve test (Slide 3): what happens in the over right after a
high-dot over?

Unit: consecutive over pairs (N, N+1) in the same innings, 2023-2026,
full-length matches. Over N+1 is always bowled by the partner bowler.
"High-dot over" = 4+ dot balls in over N (legal balls with no run).

Raw comparisons are confounded (high-dot overs cluster in the powerplay, after
wickets and on slow pitches), so each outcome is regressed on:
  high_dot (the effect we want), over number x innings, wickets down at the
  start of the over, run rate so far, and the partner bowler's leak-free
  phase economy and wicket rate.
95% intervals come from a match-clustered bootstrap.

Outcomes
- runs in over N+1 (partner's over): the release valve. Positive = batters
  take it out on the partner.
- wickets in over N+1: the "gravity" claim. Positive = pressure creates
  wickets for the partner.
- runs in over N+2 (the pressure bowler's next over), for contrast.
Minimum detectable effect (80% power, 5% two-sided) = 2.8 x standard error:
the smallest effect this data could reliably have found.
"""

import numpy as np
import pandas as pd

DATA_PATH = "data/features_with_players.parquet"
HIGH_DOTS = 4
N_BOOT = 1000
SEED = 3


def over_table() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df[~df["is_rain_shortened"]]
    df["wickets_before"] = df.groupby(["match_id", "innings"])["is_wicket"].cumsum() - df["is_wicket"]
    g = df.groupby(["match_id", "innings", "over"], sort=True)
    ov = g.agg(bowler=("bowler", "first"), runs=("total_runs", "sum"), dots=("is_dot", "sum"),
               wkts=("is_wicket", "sum"), legal=("is_legal_ball", "sum"),
               score_before=("runs_before", "first"), wkts_before=("wickets_before", "first"),
               econ=("bowler_phase_adj_economy", "first"), wkt_rate=("bowler_phase_wicket_rate", "first")
               ).reset_index()
    ov["high_dot"] = (ov["dots"] >= HIGH_DOTS).astype(int)
    return ov


def pairs(ov: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Over N joined to over N+lag of the same innings."""
    nxt = ov.copy()
    nxt["over"] -= lag
    m = ov[["match_id", "innings", "over", "high_dot", "dots", "bowler"]].merge(
        nxt, on=["match_id", "innings", "over"], suffixes=("", "_next"))
    m = m[m["legal"] == 6]                       # complete next over only
    m["next_over"] = m["over"] + lag
    m["crr"] = np.where(m["next_over"] > 0, m["score_before"] / m["next_over"], 0.0)
    return m


def design(m: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cats = pd.get_dummies(m["next_over"].astype(str) + "_" + m["innings"].astype(str), drop_first=True, dtype=float)
    wk = pd.get_dummies(pd.cut(m["wkts_before"], [-1, 1, 3, 5, 10]).astype(str), drop_first=True, dtype=float)
    cont = m[["crr", "econ", "wkt_rate"]].fillna(m[["crr", "econ", "wkt_rate"]].mean())
    X = pd.concat([m[["high_dot"]].astype(float), cont, cats, wk], axis=1)
    X.insert(0, "const", 1.0)
    return X.to_numpy(), list(X.columns)


def ols_effect(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[1]                              # column 1 = high_dot


def clustered_boot(X, y, clusters, n_boot=N_BOOT, seed=SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(clusters, return_inverse=True)
    rows_by = [np.flatnonzero(inv == k) for k in range(len(ids))]
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        idx = np.concatenate([rows_by[k] for k in pick])
        out[b] = ols_effect(X[idx], y[idx])
    return out


def analyse(m: pd.DataFrame, outcome: str, label: str) -> dict:
    X, _ = design(m)
    y = m[outcome].to_numpy(float)
    eff = ols_effect(X, y)
    boot = clustered_boot(X, y, m["match_id"].to_numpy())
    se = boot.std(ddof=1)
    hd = m["high_dot"] == 1
    base = y[~hd].mean()
    return {
        "test": label,
        "pairs": len(m),
        "after high-dot (raw)": y[hd].mean(),
        "after other (raw)": base,
        "adjusted effect": eff,
        "95% CI": f"{np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f}",
        "effect % of base": 100 * eff / base,
        "min detectable effect": 2.8 * se,
        "MDE % of base": 100 * 2.8 * se / base,
    }


def main() -> None:
    ov = over_table()
    p1, p2 = pairs(ov, 1), pairs(ov, 2)
    assert (p1["bowler"] != p1["bowler_next"]).all(), "over N+1 should always be a different bowler"

    rows = [
        analyse(p1, "runs", "Release valve: runs in partner's next over (N+1)"),
        analyse(p1, "wkts", "Gravity: wickets in partner's next over (N+1)"),
        analyse(p2, "runs", "Contrast: runs in pressure bowler's next over (N+2)"),
    ]
    res = pd.DataFrame(rows).set_index("test")

    print("=" * 110)
    print(f"RELEASE-VALVE TEST: the over after a high-dot over ({HIGH_DOTS}+ dots), 2023-2026 full-length matches")
    share = 100 * p1["high_dot"].mean()
    print(f"{len(p1):,} over pairs; {share:.1f}% of overs are high-dot. Adjusted for over number x innings, "
          f"wickets down, run rate, partner's phase stats.")
    print(f"95% intervals: match-clustered bootstrap ({N_BOOT} resamples). "
          "MDE = smallest effect detectable with 80% power.")
    print("=" * 110)
    for test, r in res.iterrows():
        print(f"\n{test}")
        print(f"  raw: {r['after high-dot (raw)']:.3f} after a high-dot over vs {r['after other (raw)']:.3f} otherwise")
        print(f"  adjusted effect: {r['adjusted effect']:+.3f} ({r['effect % of base']:+.1f}% of base), "
              f"95% CI {r['95% CI']}")
        print(f"  minimum detectable effect: +/-{r['min detectable effect']:.3f} ({r['MDE % of base']:.1f}% of base)")

    # Dose-response: runs and wickets in N+1 by dots in N (raw)
    dose = p1.assign(dots_N=p1["dots"].clip(upper=5)).groupby("dots_N").agg(
        pairs=("runs", "size"), runs_next=("runs", "mean"), wkts_next=("wkts", "mean"))
    dose.index = [f"{d}{'+' if d == 5 else ''} dots" for d in dose.index]
    print("\nRaw dose-response (dots in over N -> partner's over N+1)")
    print(dose.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
