"""Moneyball search: a cheap bowler who could fix RR's death overs?

1) Screen (raw, processed_deliveries.csv, 2023-26): overall economy > 9.0,
   60+ death balls (overs 16-20), ranked by raw death economy, with death
   wicket rate. Superstars named by the user are excluded.
2) Reliability: how much of a 60-150-ball death economy is skill?
   - split-half persistence (2023-24 -> 2025-26) of death economy and
     death wicket rate;
   - sampling noise of a death economy over n balls vs the spread between
     bowlers -> empirical-Bayes reliability and a shrunk death economy.
3) Value to RR (structured engine, defending 200 at Jaipur, Rule A): each
   squad's own optimal plan, re-optimised, then all plans scored on the same
   N_FINAL fresh chases:
     - current RR five
     - candidate replaces REPLACED (like-for-like pace swap)
     - control: a synthetic bowler with the candidate's shrunk edge moved
       from the death to the powerplay + middle overs (same size, other phases)
   The control tests the pitch claim "a death edge beats the same edge
   earlier in the innings".
Price, nationality and contract status are not in the data and are not
inferred here.
"""

import numpy as np
import pandas as pd

import rr_optimizer as ro
from match_engine import chase_success_model, load_context, with_bowler
from rr_roster import short_codes

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

CSV = "data/processed_deliveries.csv"
MIN_DEATH_BALLS = 60
MAX_OVERALL_ECON = 9.0
EXCLUDE = {"JJ Bumrah", "M Pathirana", "Rashid Khan"}
REPLACED = "Brijesh Sharma"
CONTROL = "Control: same edge in PP+Mid"


def stats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("bowler")
    return pd.DataFrame({"balls": g["legal"].sum(), "conceded": g["conceded"].sum(), "wkts": g["bw"].sum()}).assign(
        econ=lambda t: 6 * t["conceded"] / (t["balls"] + SM_EPS), wkt_rate=lambda t: t["wkts"] / (t["balls"] + SM_EPS))


def load() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    et = df["extras_type"].fillna("")
    df["legal"] = ~et.isin(["wides", "noballs"])
    df["conceded"] = df["batsman_runs"] + np.where(et.isin(["wides", "noballs"]), df["extra_runs"], 0)
    df["bw"] = df["is_bowler_wicket"].astype(bool)
    df["death"] = df["over"] >= 15
    return df


def screen(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    t = stats(df).join(stats(df[df["death"]]).add_prefix("death_"), how="inner")
    q = t[t["death_balls"] >= MIN_DEATH_BALLS].copy()
    d = df[df["death"]]
    lg_e = 6 * d["conceded"].sum() / d["legal"].sum()
    # Empirical Bayes: per-ball sd of conceded runs (death, legal balls) -> noise var of an n-ball economy.
    sd_ball = d.loc[d["legal"], "conceded"].std()
    noise_var = (6 * sd_ball) ** 2 / q["death_balls"]
    true_var = max(q["death_econ"].var() - noise_var.mean(), SM_EPS)
    q["reliability"] = true_var / (true_var + noise_var)
    q["death_econ_shrunk"] = lg_e + q["reliability"] * (q["death_econ"] - lg_e)
    q["death_econ_pctile"] = 100 * q["death_econ"].rank(pct=True)
    q["shrunk_pctile"] = 100 * q["death_econ_shrunk"].rank(pct=True)

    # Split-half persistence.
    h1 = stats(d[d["season"] <= 2024]).query("balls >= @MIN_DEATH_BALLS")
    h2 = stats(d[d["season"] >= 2025]).query("balls >= @MIN_DEATH_BALLS")
    s = h1.join(h2, lsuffix="_1", rsuffix="_2", how="inner")
    info = {"league_death_econ": lg_e, "n_qualified": len(q), "true_sd": np.sqrt(true_var),
            "noise_sd_60": 6 * sd_ball / np.sqrt(60), "observed_sd": q["death_econ"].std(),
            "split_n": len(s), "econ_corr": np.corrcoef(s["econ_1"], s["econ_2"])[0, 1],
            "wkt_corr": np.corrcoef(s["wkt_rate_1"], s["wkt_rate_2"])[0, 1]}
    mb = q[(q["econ"] > MAX_OVERALL_ECON) & ~q.index.isin(EXCLUDE)].sort_values("death_econ")
    return mb, info


def value_to_rr(candidates: list[str]) -> pd.DataFrame:
    ctx = load_context()
    venue_mult = float(ctx.venue_multiplier[ro.VENUE])
    chase_model = chase_success_model()
    base = list(ro.BOWLERS)
    i_rep = ctx.bowler_index.get_loc(REPLACED)

    squads = {"Current RR five": base}
    for c in candidates:
        squads[f"{c} for {REPLACED}"] = [c if b == REPLACED else b for b in base]
    # Control: the first candidate's engine edge at the death, moved to PP and Mid instead.
    c0 = ctx.bowler_index.get_loc(candidates[0])
    edge = ctx.phase_econ[c0, 2] - ctx.phase_econ[i_rep, 2]            # negative = cheaper
    e = ctx.phase_econ[i_rep].copy()
    e[0] += edge
    e[1] += edge
    ctx = with_bowler(ctx, CONTROL, e, ctx.phase_wkt[i_rep])
    squads[f"{CONTROL} for {REPLACED}"] = [CONTROL if b == REPLACED else b for b in base]

    plans, phase_rows = {}, []
    for name, squad in squads.items():
        ro.BOWLERS = squad
        ro.SHORT = {**short_codes([b for b in squad if b != CONTROL]), CONTROL: "CTL"}
        opt = ro.optimise(ctx, "A", 2, venue_mult, ro.DEFEND_TARGET, chase_model)
        plans[name] = opt["schedule"]
        print(f"  optimised: {name}: {ro.fmt_schedule(opt['schedule'])}", flush=True)
    ro.BOWLERS = base
    names = list(plans)
    final = ro.win_prob(ctx, [plans[n] for n in names], 2, ro.DEFEND_TARGET, venue_mult, chase_model,
                        ro.N_FINAL, ro.FINAL_SEED)
    rows = []
    for k, n in enumerate(names):
        d, ci = ro.paired_diff(final["win"][0], final["win"][k])
        rows.append({"squad": n, "win %": 100 * final["win"][k].mean(), "WPA vs current (pts)": 100 * d,
                     "+/-": 100 * ci, "plan": " ".join(b.split()[-1][:3].upper() for b in plans[n])})
    phase = pd.DataFrame(ctx.phase_econ[[ctx.bowler_index.get_loc(b) for b in base + candidates + [CONTROL]]],
                         index=base + candidates + [CONTROL], columns=["PP", "Mid", "Death"])
    return pd.DataFrame(rows).set_index("squad"), phase


def main() -> None:
    df = load()
    mb, info = screen(df)
    print("=" * 112)
    print("MONEYBALL SEARCH - 2023-2026, processed_deliveries.csv")
    print(f"Filter: overall economy > {MAX_OVERALL_ECON}, {MIN_DEATH_BALLS}+ death balls (overs 16-20), "
          f"excluding {', '.join(sorted(EXCLUDE))}")
    print("=" * 112)
    show = mb[["balls", "econ", "death_balls", "death_econ", "death_wkt_rate", "death_econ_pctile",
               "reliability", "death_econ_shrunk", "shrunk_pctile"]].head(10)
    show.columns = ["balls", "overall econ", "death balls", "death econ", "death wkt rate",
                    "death econ pctile (low=good)", "reliability", "shrunk death econ", "shrunk pctile"]
    print(show.to_string(float_format=lambda x: f"{x:.3f}" if x < 1 else f"{x:.2f}"))
    print(f"\nLeague death economy {info['league_death_econ']:.2f}; {info['n_qualified']} bowlers with "
          f"{MIN_DEATH_BALLS}+ death balls.")
    print(f"Noise vs skill: chance alone moves a 60-ball death economy by sd {info['noise_sd_60']:.2f}; "
          f"observed spread between bowlers sd {info['observed_sd']:.2f}; implied true-skill sd {info['true_sd']:.2f}.")
    print(f"Split-half persistence (2023-24 -> 2025-26, {info['split_n']} bowlers with {MIN_DEATH_BALLS}+ death "
          f"balls in both): death economy r = {info['econ_corr']:.2f}, death wicket rate r = {info['wkt_corr']:.2f}.")
    print("Teams by season (from the data):")
    for b in mb.index[:4]:
        teams = df[df["bowler"] == b].groupby("season")["bowling_team"].agg(lambda s: s.mode()[0]).to_dict()
        print(f"  {b}: {teams}")

    rr = set(ro.BOWLERS)
    cands = [b for b in mb.index if b not in rr][:2]
    print(f"\nValue to RR in the engine (candidates not already in the RR five: {', '.join(cands)})")
    res, phase = value_to_rr(cands)
    print("\nEngine phase economies used (shrunk, venue-adjusted; the control copies "
          f"{REPLACED} but takes {cands[0]}'s death edge in PP and Mid instead):")
    print(phase.to_string(float_format=lambda x: f"{x:.2f}"))
    print(f"\nDefending {ro.DEFEND_TARGET} at {ro.VENUE}: each squad's re-optimised plan, {ro.N_FINAL:,} common chases")
    print(res.to_string(float_format=lambda x: f"{x:+.2f}" if abs(x) < 20 else f"{x:.2f}"))


if __name__ == "__main__":
    main()
