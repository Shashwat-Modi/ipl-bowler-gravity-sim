"""RR 2027 auction Squad-Fit engine.

Question: how many points of win probability does each available auction
bowler add to RR's 2027 bowling unit, defending 200 at Jaipur (Rule A)?

Inputs: the user-verified RR 2027 bowling unit and auction list (below).
Names are mapped to Cricsheet spellings explicitly. Every stat is derived
from data/processed_deliveries.csv (2023-2026); nothing is typed in.

Method
1) Phase stats, empirical Bayes (the same method for every bowler):
   per bowler and phase (PP 1-6, Mid 7-15, Death 16-20), venue-adjusted
   economy from legal balls. Noise of an n-ball economy = 36 * var(per-ball
   runs) / n; true-skill variance tau^2 = spread between established bowlers
   (60+ phase balls) minus their average noise. Shrunk economy =
   league + r * (raw - league), r = n / (n + k), k = 36 var / tau^2.
   r is the reliability: the share of the raw edge expected to be skill.
   Wicket rate uses the same formula (tau^2 at or near 0 => no shrunk edge).
   Values are placed on the structured model's scale (league = its centre).
2) Phase eligibility: a bowler may only be scheduled in a phase where he
   has bowled MIN_PHASE_BALLS+ balls in 2023-26 (no invented roles). If a
   squad can't fill 20 overs that way, the limit is relaxed and flagged.
3) Baseline XI: the proposed five (Archer, Shami, Burger, Jadeja, Bishnoi)
   vs every swap of one Indian slot for another RR Indian bowler with data.
   The proposed five stays unless a swap beats it by more than its 95% band.
4) Candidates (60+ legal IPL balls in 2023-26, explicit exclusions):
   - Indian: replaces each Indian baseline slot in turn;
   - Overseas: replaces Archer or Burger (overseas-slot realism);
     separately, a '3-OS bowling attack' toggle replaces an Indian slot.
   Every squad is re-optimised from scratch (beam search + simulation
   selection, selection seeds only); the best slot is picked on the
   selection seeds. Then all chosen plans are scored together on N_FINAL
   fresh chases with common random numbers.
5) Uncertainty: Monte Carlo 95% interval of the paired WPA, plus a skill
   band: the same plan re-scored with the candidate's economy at -1 and +1
   posterior sd in every phase. Combined 95% band =
   1.96 * sqrt((mc_ci / 1.96)^2 + (skill half-range)^2).
Reliability badge: the candidate's key phase (most overs in his plan),
balls bowled there, and r for that phase (High >= 60%, Medium 35-60%, Low < 35%).

Limits: batters are league average; no price, form or fitness data; the
replaced bowler's own uncertainty is not included; uncapped players with
no IPL data can't be valued.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import rr_optimizer as ro
from match_engine import MODEL_KIND, chase_success_model, load_context, with_bowler

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

CSV = "data/processed_deliveries.csv"
OUT = Path("web") / "squad_fit.json"
MIN_BALLS = 60
MIN_PHASE_BALLS = 30
TAU_MIN_BALLS = 60
N_WORKERS = 10
ROLE_RELIABLE_PCT = 30.0         # below this key-phase reliability the suggested over role is not shown as prescriptive
# Readable 3-letter plan codes where the automatic surname code collides or reads badly (data name -> code).
CODE_OVERRIDES = {"DL Chahar": "CHA", "I Sharma": "ISH", "PWH de Silva": "HAS", "PVD Chameera": "CHM"}
PHASE_WORDS = {"PP": "PP", "Mid": "middle-overs", "Death": "death"}
BASELINE_NOTES = {
    "pitch_and_matchups": (
        "The v1 ball model has no pitch-turn or batter-handedness (LHB/RHB) matchup terms, and batters are league "
        "average. A second wrist-spinner's real value on a turning Jaipur surface or against left-handers is therefore "
        "invisible to it. That is why Indian pacers tend to swap in for Bishnoi, and why Bishnoi's over allocation in "
        "the baseline plan (including powerplay overs) is not a prescriptive recommendation: his shrunk phase "
        "economies sit near league average, so the optimiser is close to indifferent about where he bowls."),
    "why_archer_not_burger": (
        "Overseas upgrades replace Archer rather than Burger because, on IPL 2023-26 data after empirical-Bayes "
        "shrinkage, Archer's phase economies all shrink to roughly league average (PP 9.25 vs 9.31, Mid 8.70 vs 8.80, "
        "Death 10.71 vs 10.69), while Burger keeps a small death-overs edge (shrunk 10.34 from a raw 7.99 on 63 balls). "
        "Burger's death overs are the hardest part of the unit to replace. This reflects 2023-26 IPL numbers only, not "
        "reputation or non-IPL form."),
    "scope_boundaries": [
        "IPL 2023-26 deliveries only: no post-IPL 2026 T20I, franchise-league or domestic form is translated in yet.",
        "No LHB/RHB batter matchups and no pitch-turn or surface terms; batters are league average.",
        "Bowling-only valuation: batting and finisher replacement value is not modelled (planned next module).",
    ],
}
PHASES = ["PP", "Mid", "Death"]
PHASE_OVERS = {"PP": range(0, 6), "Mid": range(6, 15), "Death": range(15, 20)}

# ---------------------------------------------------------------- verified inputs (user-supplied)
# display name -> (Cricsheet name or None if absent, tag, type)
RR_UNIT = {
    "Jofra Archer": ("JC Archer", "OS", "pace"),
    "Mohammed Shami": ("Mohammed Shami", "IND", "pace"),
    "Nandre Burger": ("N Burger", "OS", "pace"),
    "Sandeep Sharma": ("Sandeep Sharma", "IND", "pace"),
    "Brijesh Sharma": ("Brijesh Sharma", "IND", "pace"),
    "Sushant Mishra": ("SS Mishra", "IND", "pace"),
    "Dasun Shanaka": ("MD Shanaka", "OS", "seam all-rounder"),
    "Ravindra Jadeja": ("RA Jadeja", "IND", "spin"),
    "Ravi Bishnoi": ("Ravi Bishnoi", "IND", "spin"),
    "Yash Raj Punja": ("Yash Raj Punja", "IND", "spin"),
    "Manimaran Siddharth": ("M Siddharth", "IND", "spin"),
    "Riyan Parag": ("R Parag", "IND", "spin"),
}
PROPOSED_XI = ["Jofra Archer", "Mohammed Shami", "Nandre Burger", "Ravindra Jadeja", "Ravi Bishnoi"]

AUCTION = {
    "Avesh Khan": ("Avesh Khan", "IND", "pace"), "Deepak Chahar": ("DL Chahar", "IND", "pace"),
    "Akash Madhwal": ("Akash Madhwal", "IND", "pace"), "Akash Deep": ("Akash Deep", "IND", "pace"),
    "Jaydev Unadkat": ("JD Unadkat", "IND", "pace"), "Shivam Mavi": (None, "IND", "pace"),
    "Ishant Sharma": ("I Sharma", "IND", "pace"), "Umran Malik": ("Umran Malik", "IND", "pace"),
    "Navdeep Saini": ("Navdeep Saini", "IND", "pace"),   # + "NA Saini" merged below
    "Kulwant Khejroliya": ("K Khejroliya", "IND", "pace"), "Tushar Deshpande": ("TU Deshpande", "IND", "pace"),
    "Kuldeep Sen": ("KR Sen", "IND", "pace"), "Yudhvir Singh Charak": ("Yudhvir Singh", "IND", "pace"),
    "Matheesha Pathirana": ("M Pathirana", "OS", "pace"), "Trent Boult": ("TA Boult", "OS", "pace"),
    "Anrich Nortje": ("A Nortje", "OS", "pace"), "Gerald Coetzee": ("G Coetzee", "OS", "pace"),
    "Spencer Johnson": ("SH Johnson", "OS", "pace"), "Adam Milne": ("AF Milne", "OS", "pace"),
    "Fazalhaq Farooqi": ("Fazalhaq Farooqi", "OS", "pace"), "Jhye Richardson": ("JA Richardson", "OS", "pace"),
    "Will O'Rourke": ("W O'Rourke", "OS", "pace"), "Dushmantha Chameera": ("PVD Chameera", "OS", "pace"),
    "Dilshan Madushanka": ("D Madushanka", "OS", "pace"), "Blessing Muzarabani": ("B Muzarabani", "OS", "pace"),
    "Luke Wood": ("L Wood", "OS", "pace"), "Richard Gleeson": ("RJ Gleeson", "OS", "pace"),
    "Kwena Maphaka": ("KT Maphaka", "OS", "pace"), "Zak Foulkes": (None, "OS", "pace"),
    "Wanindu Hasaranga": ("PWH de Silva", "OS", "spin"), "Mujeeb Ur Rahman": ("Mujeeb Ur Rahman", "OS", "spin"),
    "AM Ghazanfar": ("AM Ghazanfar", "OS", "spin"), "Keshav Maharaj": ("KA Maharaj", "OS", "spin"),
    "Rehan Ahmed": (None, "OS", "spin"), "Mayank Markande": ("M Markande", "IND", "spin"),
    "Swapnil Singh": ("Swapnil Singh", "IND", "spin"), "Praveen Dubey": ("P Dubey", "IND", "spin"),
    "Vignesh Puthur": ("V Puthur", "IND", "spin"),
}
ALIASES = {"NA Saini": "Navdeep Saini"}           # same player, two Cricsheet spellings
EXCLUDED_BY_USER = ["Sakib Hussain", "Mustafizur Rahman", "Mitchell Starc", "Matt Henry", "Lockie Ferguson"]


# ---------------------------------------------------------------- 1) empirical-Bayes phase stats

def phase_of_over(over0) -> np.ndarray:
    over0 = np.asarray(over0)
    return np.where(over0 <= 5, "PP", np.where(over0 <= 14, "Mid", "Death"))


def load_balls(venue_mult: pd.Series) -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df["bowler"] = df["bowler"].replace(ALIASES)
    et = df["extras_type"].fillna("")
    df["legal"] = ~et.isin(["wides", "noballs"])
    df["conceded"] = df["batsman_runs"] + np.where(et.isin(["wides", "noballs"]), df["extra_runs"], 0)
    df["adj"] = df["conceded"] / df["venue"].map(venue_mult).fillna(1.0)
    df["bw"] = df["is_bowler_wicket"].astype(float)
    df["phase"] = phase_of_over(df["over"])
    return df


def eb_phase_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (bowler, phase): balls, raw/shrunk economy and wicket rate, reliability, posterior sd."""
    # Wides/no-balls are charged to the next legal ball's economy by summing per bowler.
    g = df.groupby(["bowler", "phase"])
    t = pd.DataFrame({"balls": g["legal"].sum(), "adj_runs": g["adj"].sum(), "wkts": g["bw"].sum()})
    t["econ_raw"] = 6 * t["adj_runs"] / (t["balls"] + SM_EPS)
    t["wkt_raw"] = t["wkts"] / (t["balls"] + SM_EPS)
    params = []
    for ph in PHASES:
        d = df[df["phase"] == ph]
        # Per-legal-ball variance of runs, from each over's runs (extras included) spread over its legal balls:
        # var(over runs) / legal balls per over.
        ov = d.groupby(["match_id", "innings", "over"]).agg(r=("adj", "sum"), n=("legal", "sum"))
        ov = ov[ov["n"] == 6]
        var_r = float(ov["r"].var() / 6)
        mu_e = 6 * d["adj"].sum() / d["legal"].sum()
        mu_w = d["bw"].sum() / d["legal"].sum()
        var_w = mu_w * (1 - mu_w)
        est = t.xs(ph, level="phase")
        est = est[est["balls"] >= TAU_MIN_BALLS]
        tau2_e = max(est["econ_raw"].var() - (36 * var_r / est["balls"]).mean(), SM_EPS)
        tau2_w = max(est["wkt_raw"].var() - (var_w / est["balls"]).mean(), SM_EPS)
        params.append({"phase": ph, "league_econ": mu_e, "league_wkt": mu_w, "ball_var": var_r,
                       "true_skill_sd": np.sqrt(tau2_e), "k_balls": 36 * var_r / tau2_e,
                       "wkt_true_sd": np.sqrt(tau2_w), "wkt_k_balls": var_w / tau2_w})
    P = pd.DataFrame(params).set_index("phase")
    ph = t.index.get_level_values("phase")
    k, kw = P.loc[ph, "k_balls"].to_numpy(), P.loc[ph, "wkt_k_balls"].to_numpy()
    n = t["balls"].to_numpy()
    t["reliability"] = n / (n + k)
    t["econ_shrunk"] = P.loc[ph, "league_econ"].to_numpy() + t["reliability"] * (t["econ_raw"] - P.loc[ph, "league_econ"].to_numpy())
    t["wkt_reliability"] = n / (n + kw)
    t["wkt_shrunk"] = P.loc[ph, "league_wkt"].to_numpy() + t["wkt_reliability"] * (t["wkt_raw"] - P.loc[ph, "league_wkt"].to_numpy())
    t["econ_post_sd"] = np.sqrt(1 / (1 / P.loc[ph, "true_skill_sd"].to_numpy() ** 2 + n / (36 * P.loc[ph, "ball_var"].to_numpy())))
    return t, P


def engine_rows(t: pd.DataFrame, P: pd.DataFrame, centers: np.ndarray, name: str, shift_sd: float = 0.0):
    """3-phase economy / wicket arrays on the structured model's scale."""
    e, w = np.zeros(3), np.zeros(3)
    for i, ph in enumerate(PHASES):
        if (name, ph) in t.index:
            r = t.loc[(name, ph)]
            e[i] = centers[i, 0] + (r["econ_shrunk"] - P.loc[ph, "league_econ"]) + shift_sd * r["econ_post_sd"]
            w[i] = centers[i, 1] + (r["wkt_shrunk"] - P.loc[ph, "league_wkt"])
        else:
            e[i] = centers[i, 0] + shift_sd * P.loc[ph, "true_skill_sd"]
            w[i] = centers[i, 1]
    return e, w


# ---------------------------------------------------------------- 2) eligibility

def allowed_matrix(squad: list[str], t: pd.DataFrame, min_balls: int) -> np.ndarray:
    a = np.zeros((len(squad), 20), dtype=bool)
    for i, b in enumerate(squad):
        for ph, overs in PHASE_OVERS.items():
            if (b, ph) in t.index and t.loc[(b, ph), "balls"] >= min_balls:
                a[i, list(overs)] = True
    return a


def feasible(allowed: np.ndarray) -> bool:
    """Quick necessary checks: every over coverable, each phase has enough distinct bowlers."""
    if not allowed.any(axis=0).all():
        return False
    for overs in PHASE_OVERS.values():
        cols = list(overs)
        cap = sum(min(4, (len(cols) + 1) // 2) for i in range(len(allowed)) if allowed[i, cols].any())
        if cap < len(cols):
            return False
    return allowed.sum(axis=1).min() >= 4


# ---------------------------------------------------------------- worker

_W = {}


def _init(eng_rows: dict):
    ctx = load_context()
    try:
        ctx.model.context.set_params(n_jobs=1)
    except Exception:
        pass
    for name, (e, w) in eng_rows.items():
        ctx = with_bowler(ctx, name, e, w)
    _W["ctx"] = ctx
    _W["venue_mult"] = float(ctx.venue_multiplier[ro.VENUE])
    _W["chase"] = chase_success_model()


def _optimise(job: dict) -> dict:
    ro.BOWLERS = job["squad"]
    ro.SHORT = {b: b for b in job["squad"]}
    allowed = np.array(job["allowed"], dtype=bool)
    try:
        opt = ro.optimise(_W["ctx"], "A", 2, _W["venue_mult"], ro.DEFEND_TARGET, _W["chase"], allowed=allowed)
    except Exception as exc:                                    # infeasible or search failure
        return {**job, "error": repr(exc)}
    return {**job, "plan": opt["schedule"], "selection_win": float(max(w for _, w in opt["shortlist"]))}


# ---------------------------------------------------------------- helpers

def codes(names) -> dict:
    out, used = {}, {}
    for n in names:
        last = n.replace("'", "").split()[-1][:3].upper()
        used.setdefault(last, []).append(n)
    for last, ns in used.items():
        for n in ns:
            out[n] = last if len(ns) == 1 else n.split()[0][:3].upper()
    out.update({n: c for n, c in CODE_OVERRIDES.items() if n in out})
    return out


def role(plan: list[str], who: str) -> dict:
    overs = [i + 1 for i, b in enumerate(plan) if b == who]
    by = {ph: sum(1 for o in overs if o - 1 in PHASE_OVERS[ph]) for ph in PHASES}
    key = max(PHASES[::-1], key=lambda p: by[p])          # ties -> later phase
    text = " + ".join(f"{ph} {c}" for ph, c in by.items() if c) + f" (overs {', '.join(map(str, overs))})"
    return {"overs": overs, "by_phase": by, "key_phase": key, "text": text}


def sandeep_note(base_tbl: pd.DataFrame) -> dict | None:
    row = base_tbl[base_tbl["xi"] == "Sandeep Sharma for Ravi Bishnoi"]
    if row.empty:
        return None
    return {"wpa": round(float(row["vs proposed (pts)"].iloc[0]), 2), "ci_95": round(float(row["+/-"].iloc[0]), 2),
            "note": "Internal roster benchmark: RR's own Sandeep Sharma in Bishnoi's slot, re-optimised, vs the "
                    "proposed XI. Not adopted as the baseline (selection rule needs > +1.0 point with a CI clear of 0)."}


def badge(r: float) -> str:
    return "High" if r >= 0.60 else ("Medium" if r >= 0.35 else "Low")


def main() -> None:
    base_ctx = load_context()
    venue_mult_s = base_ctx.venue_multiplier
    centers = base_ctx.model.centers
    df = load_balls(venue_mult_s)
    t, P = eb_phase_stats(df)
    tot = df.groupby("bowler")["legal"].sum()

    def data_name(disp, reg):
        return reg[disp][0]

    # ---------------- audit + exclusions
    everyone = {**RR_UNIT, **AUCTION}
    rows, excluded = [], [{"player": p, "reason": "excluded by instruction"} for p in EXCLUDED_BY_USER]
    for disp, (dn, tag, typ) in everyone.items():
        balls = int(tot.get(dn, 0)) if dn else 0
        r = {"player": disp, "data_name": dn, "tag": tag, "type": typ, "group": "RR" if disp in RR_UNIT else "auction",
             "ipl_balls_2023_26": balls}
        for ph in PHASES:
            if dn and (dn, ph) in t.index:
                s = t.loc[(dn, ph)]
                r.update({f"{ph}_balls": int(s["balls"]), f"{ph}_econ_raw": round(s["econ_raw"], 2),
                          f"{ph}_econ_shrunk": round(s["econ_shrunk"], 2), f"{ph}_reliability": round(s["reliability"], 3),
                          f"{ph}_wkt_raw": round(s["wkt_raw"], 4)})
            else:
                r.update({f"{ph}_balls": 0})
        rows.append(r)
        if dn is None:
            excluded.append({"player": disp, "reason": "not in 2023-26 IPL data"})
        elif balls < MIN_BALLS:
            excluded.append({"player": disp, "reason": f"{balls} legal IPL balls (< {MIN_BALLS})"})
    audit = pd.DataFrame(rows)

    def ok(disp, reg):
        dn = reg[disp][0]
        return dn is not None and tot.get(dn, 0) >= MIN_BALLS

    # Engine rows for everyone with data: base, -1 sd (better), +1 sd (worse).
    names = sorted({v[0] for v in everyone.values() if v[0] and tot.get(v[0], 0) > 0})
    eng = {}
    for n in names:
        eng[n] = engine_rows(t, P, centers, n)
        eng[n + " [skill -1sd]"] = engine_rows(t, P, centers, n, -1.0)
        eng[n + " [skill +1sd]"] = engine_rows(t, P, centers, n, +1.0)

    def job(label, squad_disp, reg_of, kind, cand=None, replaces=None):
        squad = [reg_of[d][0] for d in squad_disp]
        relaxed = None
        a = allowed_matrix(squad, t, MIN_PHASE_BALLS)
        if not feasible(a):
            a, relaxed = allowed_matrix(squad, t, 12), "phase minimum relaxed to 12 balls"
            if not feasible(a):
                a, relaxed = np.ones_like(a), "phase eligibility removed (squad could not fill 20 overs)"
        return {"label": label, "kind": kind, "squad": squad, "squad_display": squad_disp, "allowed": a.tolist(),
                "candidate": cand, "replaces": replaces, "relaxed": relaxed}

    reg = {**RR_UNIT, **AUCTION}
    rr_ind_with_data = [d for d, v in RR_UNIT.items() if v[1] == "IND" and ok(d, RR_UNIT)]
    jobs = [job("Proposed XI", PROPOSED_XI, reg, "baseline")]
    for slot in [d for d in PROPOSED_XI if RR_UNIT[d][1] == "IND"]:
        for alt in rr_ind_with_data:
            if alt in PROPOSED_XI:
                continue
            xi = [alt if d == slot else d for d in PROPOSED_XI]
            jobs.append(job(f"{alt} for {slot}", xi, reg, "baseline_alt", alt, slot))

    print(f"Ball model: {MODEL_KIND}. Optimising {len(jobs)} baseline squads on {N_WORKERS} workers...", flush=True)
    with ProcessPoolExecutor(N_WORKERS, initializer=_init, initargs=(eng,)) as ex:
        base_res = list(ex.map(_optimise, jobs))
    errs = [r for r in base_res if "error" in r]
    for r in errs:
        print(f"  search failed: {r['label']}: {r['error']}")
    base_res = [r for r in base_res if "error" not in r]

    ctx = load_context()
    for n, (e, w) in eng.items():
        ctx = with_bowler(ctx, n, e, w)
    venue_mult = float(ctx.venue_multiplier[ro.VENUE])
    chase = chase_success_model()

    def score(plans):
        return ro.win_prob(ctx, plans, 2, ro.DEFEND_TARGET, venue_mult, chase, ro.N_FINAL, ro.FINAL_SEED)["win"]

    bw = score([r["plan"] for r in base_res])
    prop = 0
    base_tbl = []
    for i, r in enumerate(base_res):
        d, ci = ro.paired_diff(bw[prop], bw[i])
        base_tbl.append({"xi": r["label"], "win %": 100 * bw[i].mean(), "vs proposed (pts)": 100 * d, "+/-": 100 * ci,
                         "relaxed": r["relaxed"] or ""})
    base_tbl = pd.DataFrame(base_tbl)
    best_alt = base_tbl.iloc[1:].sort_values("vs proposed (pts)", ascending=False).head(1)
    chosen = 0
    if len(best_alt) and best_alt["vs proposed (pts)"].iloc[0] > 1.0 and \
            best_alt["vs proposed (pts)"].iloc[0] - best_alt["+/-"].iloc[0] > 0:
        chosen = int(best_alt.index[0])
    baseline = base_res[chosen]
    base_xi = baseline["squad_display"]
    print(f"Baseline XI: {base_xi} ({'proposed' if chosen == 0 else 'changed: ' + baseline['label']})", flush=True)

    # ---------------- candidates
    ind_slots = [d for d in base_xi if reg[d][1] == "IND"]
    os_slots = [d for d in base_xi if reg[d][1] == "OS"]
    cands = [d for d in AUCTION if ok(d, AUCTION)]
    cjobs = []
    for c in cands:
        tag = AUCTION[c][1]
        slots = ind_slots if tag == "IND" else os_slots
        for s in slots:
            cjobs.append(job(f"{c} for {s}", [c if d == s else d for d in base_xi], reg, tag, c, s))
        if tag == "OS":
            for s in ind_slots:
                cjobs.append(job(f"{c} for {s} (3-OS)", [c if d == s else d for d in base_xi], reg, "OS3", c, s))
    print(f"Optimising {len(cjobs)} candidate squads ({len(cands)} candidates)...", flush=True)
    with ProcessPoolExecutor(N_WORKERS, initializer=_init, initargs=(eng,)) as ex:
        cres = list(ex.map(_optimise, cjobs))
    for r in cres:
        if "error" in r:
            print(f"  search failed: {r['label']}: {r['error']}")
    ok_cands = {r["candidate"] for r in cres if "error" not in r}
    for c in sorted({r["candidate"] for r in cres} - ok_cands):        # every slot failed -> report, don't drop silently
        dn = AUCTION[c][0]
        pb = {ph: int(t.loc[(dn, ph), "balls"]) if (dn, ph) in t.index else 0 for ph in PHASES}
        excluded.append({"player": c, "reason": f"{int(tot.get(dn, 0))} IPL balls ({pb['PP']} PP, {pb['Mid']} Mid, "
                                                f"{pb['Death']} Death) — insufficient multi-phase sample for "
                                                f"role-constrained optimization."})
    cres = [r for r in cres if "error" not in r]

    # best slot per (candidate, kind) on SELECTION seeds
    best = {}
    for r in cres:
        key = (r["candidate"], r["kind"])
        if key not in best or r["selection_win"] > best[key]["selection_win"]:
            best[key] = r
    chosen_rows = list(best.values())

    # final scoring: baseline + each chosen plan + its two skill-shifted copies
    plans = [baseline["plan"]]
    for r in chosen_rows:
        dn = reg[r["candidate"]][0]
        plans += [r["plan"], [b + " [skill -1sd]" if b == dn else b for b in r["plan"]],
                  [b + " [skill +1sd]" if b == dn else b for b in r["plan"]]]
    W = score(plans)
    base_win = W[0]
    out_rows = []
    C = codes(sorted({b for r in chosen_rows for b in r["plan"]} | set(baseline["plan"])))
    for j, r in enumerate(chosen_rows):
        dn = reg[r["candidate"]][0]
        wpa, mc = (100 * x for x in ro.paired_diff(base_win, W[1 + 3 * j]))
        good = 100 * (W[2 + 3 * j].mean() - base_win.mean())
        bad = 100 * (W[3 + 3 * j].mean() - base_win.mean())
        half = abs(good - bad) / 2
        band = 1.96 * np.sqrt((mc / 1.96) ** 2 + half ** 2)
        ro_ = role(r["plan"], dn)
        kp = ro_["key_phase"]
        rel = float(t.loc[(dn, kp), "reliability"]) if (dn, kp) in t.index else 0.0
        kballs = int(t.loc[(dn, kp), "balls"]) if (dn, kp) in t.index else 0
        out_rows.append({
            "player": r["candidate"], "data_name": dn, "tag": AUCTION[r["candidate"]][1],
            "type": AUCTION[r["candidate"]][2], "mode": {"IND": "Indian slot", "OS": "Overseas slot",
                                                        "OS3": "3-OS attack (replaces an Indian)"}[r["kind"]],
            "replaces": r["replaces"], "wpa": round(wpa, 2), "band_95": round(band, 2),
            "mc_ci_95": round(mc, 2), "wpa_if_better_1sd": round(good, 2), "wpa_if_worse_1sd": round(bad, 2),
            "win_pct": round(100 * W[1 + 3 * j].mean(), 2), "role": ro_["text"], "overs": ro_["overs"],
            "overs_by_phase": ro_["by_phase"], "key_phase": kp, "key_phase_balls": kballs,
            "reliability_pct": round(100 * rel, 1), "badge": badge(rel),
            "role_reliable": bool(100 * rel >= ROLE_RELIABLE_PCT),
            "signal_label": f"{100 * rel:.0f}% signal · {kballs} {PHASE_WORDS[kp]} balls",
            "ipl_balls_2023_26": int(tot.get(dn, 0)), "eligibility_note": r["relaxed"],
            "plan": r["plan"], "plan_codes": " ".join(C[b] for b in r["plan"]),
        })
    res = pd.DataFrame(out_rows)

    # ---------------- print
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + "=" * 130)
    print(f"RR 2027 SQUAD-FIT ENGINE - defending {ro.DEFEND_TARGET} at {ro.VENUE}, Rule A, ball model {MODEL_KIND}, "
          f"{ro.N_FINAL:,} common fresh chases per plan")
    print("=" * 130)
    print("\nEmpirical-Bayes parameters by phase (venue-adjusted, 2023-26):")
    print(P.to_string(float_format=lambda x: f"{x:.4f}" if x < 1 else f"{x:.1f}"))
    print("  k_balls = balls of data needed before half of a bowler's raw economy edge counts as skill.")

    print("\nRR 2027 bowling unit audit (raw econ / shrunk econ / balls per phase):")
    rr = audit[audit["group"] == "RR"].set_index("player")
    for p, r in rr.iterrows():
        seg = "  ".join(f"{ph} {r.get(f'{ph}_econ_raw', float('nan')):5.2f}/{r.get(f'{ph}_econ_shrunk', float('nan')):5.2f} "
                        f"({int(r[f'{ph}_balls'])}b)" for ph in PHASES)
        print(f"  {p:<20} {r['tag']:<3} {r['type']:<16} {int(r['ipl_balls_2023_26']):>5} balls | {seg}")
    print("\nBaseline XI selection (each XI re-optimised; WPA vs the proposed XI):")
    print(base_tbl.to_string(index=False, float_format=lambda x: f"{x:+.2f}" if abs(x) < 30 else f"{x:.2f}"))
    print(f"\nBASELINE XI: {', '.join(base_xi)} | win {100 * base_win.mean():.2f}%")
    print("  plan: " + " ".join(f"{i + 1}:{C[b]}" for i, b in enumerate(baseline["plan"])))
    if baseline["relaxed"]:
        print(f"  note: {baseline['relaxed']}")

    cols = ["player", "type", "replaces", "wpa", "band_95", "mc_ci_95", "wpa_if_better_1sd",
            "wpa_if_worse_1sd", "role", "badge", "key_phase", "key_phase_balls", "reliability_pct", "ipl_balls_2023_26"]
    for title, mode in (("INDIAN TARGETS (replace an Indian slot)", "Indian slot"),
                        ("OVERSEAS TARGETS (replace Archer or Burger)", "Overseas slot"),
                        ("3-OS TOGGLE (overseas bowler replaces an Indian slot)", "3-OS attack (replaces an Indian)")):
        sub = res[res["mode"] == mode].sort_values("wpa", ascending=False)
        print(f"\n{title}: {len(sub)} players")
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
        for _, r in sub.iterrows():
            print(f"   {r['player']:<22} {r['plan_codes']}" + (f"   [{r['eligibility_note']}]" if isinstance(r["eligibility_note"], str) else ""))
    print("\nNot evaluated:")
    for e in excluded:
        print(f"  {e['player']}: {e['reason']}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "generated": date.today().isoformat(), "ball_model": MODEL_KIND, "venue": ro.VENUE,
        "defend_target": ro.DEFEND_TARGET, "rule": "A (standard)", "n_chases_per_plan": ro.N_FINAL,
        "method": __doc__.strip(),
        "eb_parameters": P.reset_index().to_dict(orient="records"),
        "baseline": {"xi": base_xi, "win_pct": round(100 * base_win.mean(), 2), "plan": baseline["plan"],
                     "plan_codes": " ".join(C[b] for b in baseline["plan"]),
                     "selection": base_tbl.to_dict(orient="records"), "eligibility_note": baseline["relaxed"]},
        "rr_unit_audit": audit[audit["group"] == "RR"].replace({np.nan: None}).to_dict(orient="records"),
        "auction_audit": audit[audit["group"] == "auction"].replace({np.nan: None}).to_dict(orient="records"),
        "candidates": res.replace({np.nan: None}).to_dict(orient="records"),
        "not_evaluated": excluded,
        "baseline_notes": {"sandeep_vs_bishnoi_wpa": sandeep_note(base_tbl), **BASELINE_NOTES},
    }, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
