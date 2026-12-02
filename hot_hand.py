"""Hot-hand tests: is there real-data evidence behind the "keep him on" instinct?

The consecutive-over rule is only worth playing reactively if something about
a bowler's *recent* over carries into his next one. The simulator can't show
that (the ball model has no "just took a wicket" input), so it is tested here
on 2023-2026 full-length matches first.

A) Momentum: the bowler's NEXT over in the same innings, after a trigger over
   - took a wicket
   - dismissed a SET batter (striker had faced SET_BALLS+ balls)
   - bowled a tight over (TIGHT_RUNS or fewer runs, 6 legal balls)
   - bowled a high-dot over (4+ dots)
   Outcome: runs and bowler wickets in his next over, vs his other next-overs.
   Under real rules that next over is 2+ overs later, so this is the closest
   observable proxy for an immediate second over: an effect that is absent
   two overs later could still exist immediately, but nothing in the data
   can show it.

B) Familiarity ("batters read him"): ball level. Does a striker score more,
   or get out less, the more balls he has already faced from THIS bowler in
   this innings? A second consecutive over hands the batters 6 more balls of
   the same bowler.

C) New-batter vulnerability: is the gap between strong and weak wicket-takers
   bigger against a batter who has just come in? If so, keeping your
   wicket-taker on after a wicket has a mechanical case.

All effects are OLS with controls (over x innings, wickets down, run rate,
the bowler's leak-free phase economy / wicket rate, and for B/C the striker's
balls faced and strike rate), 95% intervals from a match-clustered bootstrap,
minimum detectable effect = 2.8 x SE (80% power, 5% two-sided).
"""

import numpy as np
import pandas as pd

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

DATA_PATH = "data/features_with_players.parquet"
SET_BALLS = 15
TIGHT_RUNS = 4
HIGH_DOTS = 4
N_BOOT_OVER, N_BOOT_BALL = 1000, 400


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df[~df["is_rain_shortened"]].copy()
    df["wickets_before"] = df.groupby(["match_id", "innings"])["is_wicket"].cumsum() - df["is_wicket"]
    return df


# ------------------------------------------------------------------ regression

def fit(X: np.ndarray, y: np.ndarray, cols: list[int]) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[cols]


def boot(X, y, clusters, cols, n_boot, seed=SM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    _, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(inv.max() + 1))
    ends = np.append(starts[1:], len(inv))
    out = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        pick = rng.integers(0, len(starts), len(starts))
        idx = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        out[b] = fit(X[idx], y[idx], cols)
    return out


def report(label: str, eff: float, draws: np.ndarray, base: float, n: int, unit: str) -> dict:
    se = draws.std(ddof=1)
    return {"test": label, "n": n, "base": base, "effect": eff,
            "ci_lo": np.percentile(draws, 2.5), "ci_hi": np.percentile(draws, 97.5),
            "effect %": 100 * eff / (base + SM_EPS), "MDE": 2.8 * se,
            "MDE %": 100 * 2.8 * se / (base + SM_EPS), "unit": unit}


def dummies(s: pd.Series) -> pd.DataFrame:
    return pd.get_dummies(s.astype(str), drop_first=True, dtype=float)


# ------------------------------------------------------------------ A) momentum

def over_table(df: pd.DataFrame) -> pd.DataFrame:
    striker_set = (df["is_bowler_wicket"] & (df["striker_balls_faced"] >= SET_BALLS))
    df = df.assign(set_wkt=striker_set.astype(int))
    g = df.groupby(["match_id", "innings", "over"], sort=True)
    ov = g.agg(bowler=("bowler", "first"), runs=("total_runs", "sum"), dots=("is_dot", "sum"),
               bwkts=("is_bowler_wicket", "sum"), set_wkts=("set_wkt", "sum"), legal=("is_legal_ball", "sum"),
               score_before=("runs_before", "first"), wkts_before=("wickets_before", "first"),
               econ=("bowler_phase_adj_economy", "first"), wkt_rate=("bowler_phase_wicket_rate", "first")
               ).reset_index()
    return ov


def next_over_pairs(ov: pd.DataFrame) -> pd.DataFrame:
    """Each over joined to the same bowler's next over in the same innings."""
    ov = ov.sort_values(["match_id", "innings", "bowler", "over"])
    nxt = ov.groupby(["match_id", "innings", "bowler"]).shift(-1)
    m = ov.join(nxt, rsuffix="_next").dropna(subset=["over_next"])
    m = m[(m["legal"] == 6) & (m["legal_next"] == 6)].copy()
    m["gap"] = (m["over_next"] - m["over"]).astype(int)
    m["over_next"] = m["over_next"].astype(int)
    m["crr"] = np.where(m["over_next"] > 0, m["score_before_next"] / m["over_next"], 0.0)
    m["t_wicket"] = (m["bwkts"] > 0).astype(float)
    m["t_set_wicket"] = (m["set_wkts"] > 0).astype(float)
    m["t_tight"] = (m["runs"] <= TIGHT_RUNS).astype(float)
    m["t_high_dot"] = (m["dots"] >= HIGH_DOTS).astype(float)
    return m


def momentum(m: pd.DataFrame) -> list[dict]:
    cont = m[["crr", "econ_next", "wkt_rate_next"]].astype(float)
    cont = cont.fillna(cont.mean())
    ctrl = pd.concat([cont, dummies(m["over_next"].astype(str) + "_" + m["innings"].astype(str)),
                      dummies(pd.cut(m["wkts_before_next"], [-1, 1, 3, 5, 10])),
                      dummies(m["gap"].clip(upper=4))], axis=1)
    out = []
    triggers = {"t_wicket": "took a wicket", "t_set_wicket": f"dismissed a set batter ({SET_BALLS}+ balls)",
                "t_tight": f"tight over ({TIGHT_RUNS} or fewer runs)", "t_high_dot": f"high-dot over ({HIGH_DOTS}+ dots)"}
    for t, name in triggers.items():
        X = pd.concat([m[[t]], ctrl], axis=1)
        X.insert(0, "const", 1.0)
        X = X.to_numpy(float)
        for y_col, unit in (("runs_next", "runs"), ("bwkts_next", "wkts")):
            y = m[y_col].to_numpy(float)
            eff = fit(X, y, [1])[0]
            draws = boot(X, y, m["match_id"].to_numpy(), [1], N_BOOT_OVER)[:, 0]
            base = y[m[t] == 0].mean()
            r = report(f"After '{name}' -> his next over", eff, draws, base, len(m), unit)
            r["triggered"] = int(m[t].sum())
            out.append(r)
    return out


# ------------------------------------------------------------------ B) + C) ball level

def ball_table(df: pd.DataFrame) -> pd.DataFrame:
    b = df[df["is_ball_faced"] == 1].copy() if "is_ball_faced" in df else df[df["is_legal_ball"]].copy()
    b["vs_bowler_prior"] = b.groupby(["match_id", "innings", "batter", "bowler"]).cumcount()
    b["crr"] = b["current_run_rate"].fillna(0.0)
    return b


def ball_controls(b: pd.DataFrame) -> pd.DataFrame:
    cont = b[["crr", "bowler_phase_adj_economy", "bowler_phase_wicket_rate", "striker_adjusted_strike_rate"]].astype(float)
    cont = cont.fillna(cont.mean())
    return pd.concat([cont, dummies(b["over"].astype(str) + "_" + b["innings"].astype(str)),
                      dummies(pd.cut(b["wickets_before"], [-1, 1, 3, 5, 10])),
                      dummies(pd.cut(b["striker_balls_faced"], [-1, 4, 9, 19, 29, 500]))], axis=1)


def familiarity(b: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    bucket = pd.cut(b["vs_bowler_prior"], [-1, 0, 5, 11, 500], labels=["0", "1-5", "6-11", "12+"])
    D = pd.get_dummies(bucket, dtype=float)[["1-5", "6-11", "12+"]]
    X = pd.concat([D, ball_controls(b)], axis=1)
    X.insert(0, "const", 1.0)
    X = X.to_numpy(float)
    out, table = [], []
    for y_col, unit in (("batsman_runs", "runs/ball"), ("is_bowler_wicket", "wkts/ball")):
        y = b[y_col].to_numpy(float)
        eff = fit(X, y, [1, 2, 3])
        draws = boot(X, y, b["match_id"].to_numpy(), [1, 2, 3], N_BOOT_BALL)
        base = y[bucket == "0"].mean()
        for k, lab in enumerate(["1-5", "6-11", "12+"]):
            out.append(report(f"Striker has already faced {lab} balls from this bowler (vs 0)",
                              eff[k], draws[:, k], base, int((bucket == lab).sum()), unit))
    raw = b.assign(bucket=bucket).groupby("bucket", observed=True).agg(
        balls=("batsman_runs", "size"), runs_per_ball=("batsman_runs", "mean"), wkt_per_ball=("is_bowler_wicket", "mean"))
    return out, raw


def new_batter(b: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    new = (b["striker_balls_faced"] < 6).astype(float)
    wr = b["bowler_phase_wicket_rate"]
    good = (wr >= wr.quantile(2 / 3)).astype(float)
    inter = new * good
    ctrl = ball_controls(b)
    X = pd.concat([new.rename("new"), good.rename("good"), inter.rename("new_x_good"), ctrl], axis=1)
    X.insert(0, "const", 1.0)
    X = X.to_numpy(float)
    y = b["is_bowler_wicket"].to_numpy(float)
    eff = fit(X, y, [3])[0]
    draws = boot(X, y, b["match_id"].to_numpy(), [3], N_BOOT_BALL)[:, 0]
    base = y[(new == 1)].mean()
    out = [report("Extra wicket edge of a top-third wicket-taker vs a NEW batter (<6 balls), beyond his usual edge",
                  eff, draws, base, int(new.sum()), "wkts/ball")]
    raw = b.assign(batter_state=np.where(new == 1, "new (<6 balls)", "set (6+ balls)"),
                   bowler=np.where(good == 1, "top-third wicket-taker", "others")).pivot_table(
        index="batter_state", columns="bowler", values="is_bowler_wicket", aggfunc="mean")
    return out, raw


# ------------------------------------------------------------------ main

def show(rows: list[dict]) -> None:
    for r in rows:
        scale = 6 if r["unit"].endswith("/ball") else 1
        per = " (x6 = per over)" if scale == 6 else ""
        trig = f", {r['triggered']:,} triggers" if "triggered" in r else ""
        print(f"  {r['test']} [{r['unit']}{per}]")
        print(f"    base {scale * r['base']:.3f} | effect {scale * r['effect']:+.3f} "
              f"(95% CI {scale * r['ci_lo']:+.3f} to {scale * r['ci_hi']:+.3f}) = {r['effect %']:+.1f}% | "
              f"MDE +/-{scale * r['MDE']:.3f} ({r['MDE %']:.0f}%) | n {r['n']:,}{trig}")


def main() -> None:
    df = load()
    print("=" * 112)
    print("HOT-HAND TESTS - 2023-2026 full-length IPL matches. Controls: over x innings, wickets down, run rate,")
    print("bowler's leak-free phase stats (+ striker balls faced / strike rate at ball level). Match-clustered bootstrap.")
    print("=" * 112)

    m = next_over_pairs(over_table(df))
    print(f"\nA) MOMENTUM - the same bowler's next over in the innings ({len(m):,} over pairs; "
          f"gap to next over: {m['gap'].value_counts(normalize=True).sort_index().head(3).round(2).to_dict()})")
    show(momentum(m))

    b = ball_table(df)
    fam, fam_raw = familiarity(b)
    print(f"\nB) FAMILIARITY - does seeing more of a bowler help the striker? ({len(b):,} balls faced)")
    show(fam)
    print("  raw by balls already faced from this bowler:")
    print("  " + fam_raw.to_string(float_format=lambda x: f"{x:.4f}").replace("\n", "\n  "))

    nb, nb_raw = new_batter(b)
    print("\nC) NEW-BATTER VULNERABILITY - should the wicket-taker stay on at the new batter?")
    show(nb)
    print("  raw bowler-wicket rate per ball:")
    print("  " + nb_raw.to_string(float_format=lambda x: f"{x:.4f}").replace("\n", "\n  "))


if __name__ == "__main__":
    main()
