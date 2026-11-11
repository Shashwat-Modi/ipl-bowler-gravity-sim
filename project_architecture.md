# IPL Bowler Gravity & Consecutive Over Simulation (RR Strategy)

## Business Objective
Evaluate a proposed rule change (allowing bowlers to bowl consecutive overs in T20s) for the Rajasthan Royals Data Science team. We hypothesize that extending a restrictive bowler's spell forces batters into mathematically risky shots due to compounding Required Run Rate (RRR) pressure.

## The "Gravity" Concept
Elite bowlers create pressure (dot balls, low economy) that often results in wickets for their partner in the following over. We need to quantify this "cross-over pressure" to build a true Wicket Impact metric.

## Technical Pipeline
1. **Data Parsing:** Flatten nested Cricsheet ball-by-ball JSON (2023-2026) into a Pandas DataFrame.
2. **Feature Engineering:** Calculate rolling pressure metrics per ball (e.g., rolling dot ball percentage over the last 12 balls, current RRR, venue pacing proxy).
3. **Modeling (LightGBM):** Train a model to predict `wicket_probability` and `expected_runs` for any given delivery based on match state and pressure features.
4. **Simulation (Monte Carlo):** Build a state machine to simulate 10,000 iterations of hypothetical over sequences (e.g., Bumrah bowling overs 14 and 15 consecutively), updating the RRR and Pressure features dynamically to output variance in runs and wickets.