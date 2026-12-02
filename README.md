# IPL Match Engine, Tactics Tests & 2027 Squad-Fit Valuation

A ball-by-ball IPL match engine built from four seasons of Cricsheet data (2023–2026: 293 matches, 69,764 deliveries). It tests bowling tactics by simulation, checks popular cricket beliefs against real data, and values auction bowlers by how many points of win probability they add to a specific bowling unit.

## The story

1. **The question.** Should a bowler be allowed to bowl two overs in a row (a 12-ball spell)? Behind that idea sits a common belief: dot-ball "pressure" and "momentum" carry over into the next over.
2. **The myth didn't survive the data.**
   - Across the whole match, the best plan with a consecutive pair allowed is within about a quarter of a win-probability point of the best standard plan.
   - Pressure from one bowler doesn't create wickets for his partner.
   - A bowler who has just taken a wicket or bowled a tight over doesn't carry a measurable hot hand into his next over.
3. **One exception: the death-overs "Desperation Climax".**
   - At the start of over 19, with 20–24 runs needed, letting an elite death bowler (Bumrah-class) bowl both remaining overs is worth **+6.2 to +6.9 win-probability points** over the best legal order.
   - For RR's own death pair the same card is worth at most +2.4.
   - The rule has value in one narrow situation, and only if you have the bowler for it.
4. **I caught a modelling bug and rebuilt the model.**
   - The first ball model was a free LightGBM classifier. In thin data at the death it learned a non-monotone bowler response: a 12.0-economy bowler was predicted to concede *less* than a 10.0.
   - That artefact drove an early headline (a +3.0 point rotation gain and "never bowl Burger at the 20th").
   - I replaced it with `structured_model.py`: LightGBM for the match context, plus a monotone parametric layer for the bowler. Test log loss is unchanged (1.6136 vs 1.6132), and a better bowler is never predicted to be worse.
   - The rotation gain re-measured at **+2.0 points**.
5. **I extended the engine into a 2027 Squad-Fit tool.**
   - For each available auction bowler: the win probability he adds to RR's 2027 unit, with an honest uncertainty band, his best 20-over role, and a reliability badge saying how much of his record is skill and how much is noise.

## Key findings

All engine results: Rajasthan Royals at Sawai Mansingh Stadium, Jaipur. Every plan is re-optimised, then scored on 20,000 simulated chases with common random numbers and a fresh seed that wasn't used to choose plans.

| Question | Result |
|---|---|
| Does the consecutive-over rule (Rule B) beat standard rules (Rule A)? | **No.** Rule B − Rule A: −0.15 points bowling first, +0.23 defending 200 (original free LightGBM model). |
| Does dot-ball pressure create wickets for the partner? | **No.** +0.020 wickets per over (95% CI −0.016 to +0.056). The test could detect a change of ±17%. |
| Do batters "release" the pressure against the partner? | **No.** −0.21 runs (95% CI −0.51 to +0.12). The test could detect a change of ±0.44 runs. |
| Hot hand: after a wicket, is his next over cheaper? | **No clear effect.** −0.17 runs (95% CI −0.43 to +0.09); wickets ≈ 0 (MDE ±13%). |
| Hot hand: after a tight over (≤ 4 runs)? | **Borderline.** −0.31 runs (95% CI −0.60 to +0.02); wickets ≈ 0. |
| Do batters get "used to" a bowler within an innings? | **Yes.** After 1–5 balls of a bowler, the striker scores +0.87 runs per over (95% CI +0.65 to +1.09) and after 6–11 balls, +1.19 runs per over. A second straight over hands them more looks. |
| Is a past wicket rate a skill that persists? | **No.** Split-half correlation of death wicket rate is −0.14; death economy is 0.46. The fitted wicket-skill term is zero in every phase. |
| When is a consecutive-over card worth playing? | **Only at the death.** Elite bowler with 20–24 needed at over 19: **+6.2 to +6.9 points**. RR's best death pair: at most +2.4. Momentum card at the data's estimate: +0.2 to +0.8. |
| Is a death-overs edge worth more than the same edge earlier? | **No.** The same economy edge was worth +1.31 at the death and +1.96 spread across the powerplay and middle overs. |
| Does the engine beat a sensible captain's rotation? | **Yes, modestly.** **+1.98 ± 0.35 points** defending 200 (structured model). Most of the gain comes from giving Burger three of the last five overs. |
| Is the engine's live win probability better than a simple model? | **No.** On 2026 chases its Brier score is +0.0074 worse than a logistic model (95% CI −0.003 to +0.019). |

### 2027 Squad-Fit headline (`web/squad_fit.json`)

- **Baseline XI:** Archer, Shami, Burger, Jadeja, Bishnoi. It wins **60.52%** of chases defending 200.
  - No swap with another RR bowler beat it by more than 1 point with a confidence interval clear of zero.
  - **Internal benchmark:** Sandeep Sharma in Bishnoi's slot is worth +0.65 ± 0.19, nearly as much as the best Indian auction option.
- **Signal vs noise.** Only three candidates have both a positive estimate and a meaningful sample:

| Candidate | Slot | WPA ± 95% band | Signal |
|---|---|---|---|
| Matheesha Pathirana | overseas, for Archer (3-OS: for Bishnoi) | +1.09 ± 2.41 (3-OS +1.35 ± 2.23) | 48% · 385 death balls |
| Avesh Khan | Indian, for Bishnoi | +0.73 ± 2.06 | 46% · 354 death balls |
| Trent Boult | overseas, for Archer (3-OS: for Bishnoi) | +0.70 ± 2.29 (3-OS +1.24 ± 1.97) | 33% · 205 death balls |

- **Every 95% band includes zero.** Once you count the uncertainty about each bowler's true skill, the engine can rank candidates but cannot promise any of them is an upgrade.
- For every other bowler, empirical-Bayes shrinkage pulls the record most of the way to league average (signal under 30%). The tool reports those players as *role-insensitive* rather than assigning them a specific job.

## How it works

```
Cricsheet JSON ─► parse ─► ball features ─► leak-free player form
                                                   │
              context LightGBM  +  monotone bowler layer  (structured_model.py)
                                                   │
                     calibrated Monte Carlo simulator (match_engine.py)
                                                   │
   beam-search DP optimizer ─► simulation shortlist ─► fresh-seed 20,000-chase scoring
                                                   │
        scenario cards · hot-hand tests · live-WP check · 2027 Squad-Fit (squad_fit.py)
```

1. **Ingestion and parsing** (`data_ingestion.py`, `data_parser.py`)
   - Legal-ball counting: wides and no-balls don't count.
   - Bowler-credited wickets: no credit for run-outs.
   - Flags rain-shortened matches.
   - Checks that each full-length match's target equals the first-innings total + 1.
2. **Features** (`feature_engineering.py`, `player_features.py`)
   - Match state: run rate, required rate, rolling 12-ball dot %, striker balls faced, wickets.
   - Venue-adjusted, phase-specific player form, computed only from matches before the current one.
3. **Ball model** (`structured_model.py`)
   - Predicts each ball's outcome (0/1/2/3/4/6/wicket/extra) as p_k ∝ p_ctx,k · exp(a·z_econ·runs_k + (b·z_wkt + c·z_econ)·1[wicket]), with one a, b, c per phase.
   - p_ctx is a LightGBM model with no bowler inputs.
   - a and b are bounded at ≥ 0, so a better bowler is never predicted to be worse.
   - Training: context on 2023–24, layer fitted on 2025, context refit on 2023–25, tested on 2026.
4. **Simulator** (`match_engine.py`, `calibration.py`)
   - A vectorised ball-by-ball Monte Carlo.
   - Each innings draws a match-conditions effect θ ~ N(μ, σ) and tilts every ball by exp(θ·runs).
   - It can start mid-innings from any real match state.
5. **Optimizer** (`rr_optimizer.py`)
   - Beam search (width 200) with dynamic-programming state merging generates candidate plans that respect the 4-over quota and the no-consecutive-overs rule.
   - Selection runs on separate seeds: 300 sims to screen, then 4,000 for the top 12.
   - The chosen plans are then re-scored on a fresh seed to avoid the winner's curse.
6. **Squad-Fit** (`squad_fit.py`)
   - Phase-specific empirical-Bayes shrinkage.
   - Phase eligibility: no invented roles.
   - Overseas-slot rules, plus a separate 3-overseas-attack toggle.
   - Every squad is re-optimised from scratch.
   - Uncertainty combines simulation noise and ±1 posterior-sd skill bands.

## Calibration and validation

| Check | Result |
|---|---|
| Ball model, 2026 test log loss | Structured 1.6136 · free LightGBM 1.6132 · context only 1.6140 · class-frequency baseline 1.6580 |
| Innings-1 totals (the calibration target) | Real mean 190.3 / sd 35.6 → calibrated simulator 190.0 / 35.8 (raw simulator: 185.9 / 29.6) |
| Chase success at target 200 (out of sample) | Raw simulator 31.5%, i.e. it defends 69% of the time and is **outside** the real 95% CI. Calibrated simulator: 38.3%, **inside** the real 35.9–66.6% interval (μ = +0.006, σ = 0.040) |
| Live win probability on 2026 chases | Brier 0.1237 (engine) vs 0.1163 (logistic), not significantly different. Both underpredict 2026 chases: the 2026 chase win rate was 63.4%, against 45–51% in 2023–25. |
| Seed stability (original free model) | The optimal plan differed under all 5 training seeds. The gain over the captain ranged from +1.9 to +4.0. This led to the move to the structured model. |

## Limitations

- **Bowling only.** Batters are league average. Batting, finishing and all-rounder value are not modelled; that's the next module.
- **No matchups.** There are no left- or right-hand batter terms and no pitch-turn or surface terms. That's why the engine is indifferent to dropping a second spinner such as Bishnoi.
- **IPL 2023–26 only.** No T20I, franchise-league or domestic form after IPL 2026 is translated in. Uncapped players with no IPL record can't be valued.
- **Bowler identity is a weak signal.** Death economy persists at r ≈ 0.46 and wicket rate not at all. Empirical-Bayes shrinkage is heavy (about 413 death balls before half of a raw edge counts as skill), so candidate WPAs are small and their bands wide.
- **The exact optimal plan is not stable**; the leading plans finish within a fraction of a point of each other. Read the shared pattern, not the order of individual overs.
- **Not included:** price, contract, fitness or form data. Extras are simulated as wides. The Rule A vs Rule B comparison ran on the original free LightGBM model.
- **Live win probability:** not better than a logistic benchmark, and both missed 2026's shift toward successful chases.

## Tech stack

Python 3.13 · pandas / NumPy / PyArrow · LightGBM · scikit-learn · SciPy (bounded MLE, assignment bounds) · vectorised Monte Carlo · beam search with dynamic programming · empirical Bayes · match-clustered bootstrap · matplotlib

## How to run

```bash
python -m venv venv && venv/Scripts/activate      # or: source venv/bin/activate
pip install -r requirements.txt

# data and features
python data_ingestion.py       # download Cricsheet IPL JSON (2023-2026)
python data_parser.py          # -> data/processed_deliveries.csv / .parquet
python feature_engineering.py  # ball-level match-state features
python player_features.py      # leak-free, venue-adjusted, phase-specific player form

# models and simulator
python train_model.py          # free LightGBM ball model (benchmark) -> lgbm_model.pkl
python structured_model.py     # context LightGBM + monotone bowler layer -> structured_model.pkl
python calibration.py          # fit + validate match-conditions effect (uses IPL_BALL_MODEL, default structured)

# analyses
python rr_optimizer.py         # Rule A vs Rule B, both innings
python pitch_wpa.py            # captain templates vs optimal engine (defending 200)
python release_valve.py        # partner pressure / release-valve test (real data)
python hot_hand.py             # momentum, familiarity, new-batter tests (real data)
python scenario_engine.py      # leverage map, death-finish card, momentum card
python wp_check.py             # live win-probability check on 2026 chases
python moneyball.py            # death-specialist screen + "death edge vs early edge" control
python squad_fit.py            # 2027 auction Squad-Fit -> web/squad_fit.json (~3 h on 10 workers)
```

Set `IPL_BALL_MODEL=free` to run any engine script on the original LightGBM model.

Earlier, superseded analyses kept for the record:
- `seed_ensemble.py` and `phase_swap.py`: 5-seed free-model studies;
- `rr_audit.py` and `sanity_matrix.py`: roster and phase validation;
- `phase_2_analysis.py`, `phase_5_gravity.py`, `simulator.py` and `rolling_simulator.py`: first gravity and consecutive-over tests.

## Data

Ball-by-ball data from [Cricsheet](https://cricsheet.org), used under its open data licence. Raw and processed data and trained model files are not committed; the scripts above re-create them.
