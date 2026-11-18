# IPL 20-Over Match Engine & Strategy Simulator

A ball-by-ball IPL match engine, built from four seasons of Cricsheet data (2023–2026), that tests bowling tactics by simulation and searches for the best 20-over bowling plan.

## The story

The project started as a test of a tactical gimmick: **what if a bowler could bowl two overs in a row (12 consecutive balls)?** Behind it sat a popular idea: dot-ball "pressure" from one bowler creates wickets for the bowler at the other end.

The data says no.

- **No consecutive-over edge.** The best plan under the hypothetical rule is within one win-probability point of the best standard plan, in both innings and in either direction.
- **No carry-over pressure.** After a high-dot over, the partner's next over brings neither more wickets ("gravity") nor more runs ("release valve").

The engine built to run those tests turned out to be the useful part. Under **standard rules**, it finds bowling rotations that beat a sensible captain's template by a few win-probability points.

## Headline results

All scenarios are Rajasthan Royals at Sawai Mansingh Stadium, Jaipur. The bowlers are RR's top five by 2026 overs, each bowling 4 overs. Every plan is evaluated on 20,000 simulated innings, with common random numbers and a fresh seed that wasn't used to choose the plans.

| Question | Result |
|---|---|
| Does the consecutive-over rule help? | **No.** Rule B minus Rule A: −0.15 win points bowling first, +0.23 defending 200. Repeat runs show the same thing: under ±1 point. |
| Does dot-ball pressure create wickets for the partner? | **No.** +0.020 wickets per over (95% CI −0.016 to +0.056). The test could detect a change of ±17%. |
| Do batters "release" the pressure against the partner? | **No.** −0.21 runs in the partner's next over (95% CI −0.51 to +0.12). The test could detect a change of ±0.44 runs. |
| Does the engine beat a sensible captain? | **Yes, modestly.** +2.6 to +4.2 win-probability points when defending 200, depending on the model's training seed. The intervals within each run are about ±0.4. |

Defending 200, latest run:

| Plan | RR win % | Runs conceded | WPA of the engine |
|---|---|---|---|
| Captain template (data-led) | 50.3% | 186.2 | +3.9 ± 0.4 |
| Captain template (spearhead) | 50.0% | 186.3 | +4.2 ± 0.4 |
| Engine, conventional roles only | 52.5% | 185.4 | +1.7 ± 0.3 |
| **Engine, unrestricted** | **54.1%** | **184.9** | — |

## How it works

```
Cricsheet JSON ─► parse ─► ball features ─► player form ─► LightGBM ball model
                                                              │
                         calibrated Monte Carlo simulator ◄───┘
                                        │
                beam-search DP optimizer ─► simulation selection ─► fresh-seed evaluation
```

1. **Ingestion and parsing** (`data_ingestion.py`, `data_parser.py`)
   - Covers 293 matches and 69,764 deliveries.
   - Counts legal balls properly (wides and no-balls don't count) and credits wickets to the right person (no bowler credit for run-outs).
   - Flags rain-shortened matches.
   - Checks that every full-length match's target equals the first-innings total + 1.
2. **Ball features** (`feature_engineering.py`): run rates, required rate, a rolling 12-ball dot percentage, striker balls faced, and wickets fallen. Every feature uses only balls already bowled.
3. **Player form** (`player_features.py`): venue-adjusted bowler and striker stats, using only matches before the current one (see below).
4. **Ball model** (`train_model.py`)
   - A LightGBM multiclass model predicts each ball's outcome: 0, 1, 2, 3, 4, 6, wicket or extra.
   - It trains on 2023–24, uses 2025 to pick the number of trees, refits on 2023–25, and tests on 2026.
   - 2026 test log loss is 1.613, against 1.658 for a class-frequency baseline.
5. **Simulator** (`match_engine.py`, `calibration.py`)
   - A vectorized ball-by-ball Monte Carlo.
   - Common random numbers give tight paired comparisons between plans.
   - Calibrated against real innings (see below).
6. **Optimizer** (`rr_optimizer.py`, `pitch_wpa.py`)
   - Beam search with dynamic-programming state merging (width 200) generates candidate plans.
   - The plans are ranked by simulated win probability, then the chosen plans are re-evaluated on a fresh seed to avoid the winner's curse.

## Modelling details

### Phase-specific Bayesian shrinkage
Bowling changes by phase: powerplay (overs 1–6), middle (7–15) and death (16–20). That covers both the ball getting older and the job changing. So each bowler gets a separate, venue-adjusted economy and wicket rate for each phase, shrunk toward a prior:

- **Regular in the phase:** shrunk toward the league phase average with a 60-ball prior.
- **Thin sample (fewer than 60 balls):** shrunk toward the *75th-percentile* economy and *25th-percentile* wicket rate. This is a deliberately unfavourable prior.
- **Out of role** (bowls the phase less often than a typical bowler): the prior weight grows to 60 / role_ratio² balls, and its target moves toward the unfavourable percentiles.

The reason is **phase-selection bias**. Captains give a middle-overs spinner a death over only when conditions suit, so a few good death overs from a spinner are weak evidence. Without this correction, small, selection-biased samples outranked established death bowlers.

### Calibration
On its own, the ball model makes innings too alike: too few 140s and 230s. Its league-average attack defended 200 in about 67% of chases, against roughly 53% in reality.

To fix this, each simulated innings draws a match-conditions effect θ ~ N(μ, σ) and tilts every ball's outcome probabilities by exp(θ · runs).

- **Fit:** μ and σ are fitted only to the mean and spread of real first-innings totals.
- **Check:** the calibrated simulator predicts 39.8% chase success at a target of 200, inside the real 95% interval (35.9–66.6%).

### Innings 1 vs innings 2
- **Innings 1 (bowling first):** win probability = 1 − P(a league-average side chases RR's total + 1), from a logistic fit on all full-length 2023–26 chases.
- **Innings 2 (defending a target):** the simulation plays the chase out ball by ball, with run rate, required rate and wickets all moving. It ends when the target is reached, the side is all out, or the overs run out. A tie counts as half a win.

### The release-valve test
`release_valve.py` uses 10,147 consecutive over pairs. For each one, it regresses runs and wickets in over N+1 (always the partner's over) on whether over N had 4+ dots. The regression controls for over × innings, wickets down, run rate, and the partner's phase stats.

- **Intervals:** 95% intervals come from a bootstrap that resamples whole matches.
- **Minimum detectable effects** (80% power) are reported, so the null results come with the size of effect they rule out.

## Limitations

- **Bowler identity is a weak signal.** In the data, only about 37% of a bowler's past death-over economy edge persists, and the model captures about 60% of that. This caps what any bowling plan can be worth.
- **The exact optimal sequence isn't stable.** Many plans finish within a fraction of a point of each other, and retraining the model with a different seed changes which one comes first. The size of the gain over a captain's template holds up much better than any single sequence. Read the recommended plan as one of a family of near-equivalent plans.
- **Simplifications:**
  - batters are league-average;
  - extras are simulated as wides;
  - there are no batter-bowler matchups or left/right-hand effects;
  - bowling roles are inferred from usage, because Cricsheet has no bowling-style field.
- **The intervals are Monte Carlo intervals only.** They don't include uncertainty in the player statistics.

## Tech stack

Python 3.13 · pandas / NumPy / PyArrow · LightGBM · scikit-learn · SciPy (assignment-bound heuristic) · Monte Carlo simulation · Beam search with dynamic programming · matplotlib

## Running it

```bash
python -m venv venv && venv/Scripts/activate      # or source venv/bin/activate
pip install -r requirements.txt

python data_ingestion.py       # download Cricsheet IPL JSON (2023-2026)
python data_parser.py          # flatten to data/processed_deliveries.csv/.parquet
python feature_engineering.py  # ball-level features
python player_features.py      # leak-free player form + current-form snapshot
python train_model.py          # LightGBM ball model -> lgbm_model.pkl
python calibration.py          # fit + validate the simulator
python pitch_wpa.py            # captain baselines vs optimal engine (defending 200)
python rr_optimizer.py         # Rule A vs Rule B, both innings
python release_valve.py        # pressure / release-valve test
```

Supporting analyses:
- `rr_audit.py`: roster and phase audit.
- `sanity_matrix.py`: bowler × phase validation gate.
- `phase_2_analysis.py` and `phase_5_gravity.py`: earlier gravity tests.
- `simulator.py` and `rolling_simulator.py`: consecutive-over "trap" tests over a single block of overs.

## Data

Ball-by-ball data from [Cricsheet](https://cricsheet.org), used under its open data licence. Raw and processed data are not committed; they are re-created by the scripts above.
