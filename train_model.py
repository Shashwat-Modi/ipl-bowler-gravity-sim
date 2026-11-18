"""Phase 4: LightGBM multiclass model of the outcome of each ball.

Classes: "0", "1", "2", "3", "4", "6", "wicket", "extra"
- wicket: any ball with a dismissal (takes priority, incl. run-outs off wides).
- extra:  any other wide or no-ball.
- legal balls are classed by total runs (byes/leg-byes count as runs);
  the rare 5 (overthrows) is grouped with 4.

Split: train on 2023-2025, test on 2026. 2025 is first used as a validation
set to pick the number of trees, then the model is refit on all of 2023-2025.

Also reported, for context:
- a baseline that always predicts the training class frequencies, and
- an ablation without rolling_12_ball_dot_pct, to measure how much the
  dot-ball pressure feature actually adds.
"""

import pickle
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

# LightGBM 4.7 deprecates eval_set, but its replacement (eval_X/eval_y)
# rejects string class labels, so keep eval_set and hide that one warning.
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

DATA_PATH = Path("data") / "features_with_players.parquet"
MODEL_PATH = Path("lgbm_model.pkl")

FEATURES = [
    "current_run_rate", "required_run_rate", "rolling_12_ball_dot_pct",
    "striker_balls_faced", "is_new_batter", "legal_balls_before", "wickets_fallen",
    # Venue-adjusted, shrunk striker stats from player_features.py
    "striker_adjusted_strike_rate",
    # Bowler quality for the current over's phase (PP / Mid / Death).
    # Overall bowler economy/wicket rate are deliberately left out: with them in,
    # the model leaned on overall economy and rated Jadeja the best death bowler
    # despite his poor death record. Phase-only stats give the same log loss
    # and respect phase suitability.
    "bowler_phase_adj_economy", "bowler_phase_wicket_rate",
    # Setting a total vs chasing, and how high-scoring the ground is
    "innings", "venue_multiplier",
]
CLASSES = ["0", "1", "2", "3", "4", "6", "wicket", "extra"]
TEST_SEASON = 2026
VALID_SEASON = 2025
RRR_CAP = 36.0  # a six off every ball; beyond this the chase is effectively over

PARAMS = dict(
    objective="multiclass",
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    n_estimators=2000,
    random_state=SM_SEED,
    verbose=-1,
)


def outcome_label(df: pd.DataFrame) -> pd.Series:
    runs = df["total_runs"].clip(upper=6).replace(5, 4).astype(str)
    label = runs.where(df["is_legal_ball"], "extra")
    return label.where(~df["is_wicket"], "wicket")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["match_id", "innings"])["is_wicket"]
    df["wickets_fallen"] = g.cumsum() - df["is_wicket"]  # before this ball
    df["required_run_rate"] = df["required_run_rate"].clip(upper=RRR_CAP)
    df["is_new_batter"] = df["is_new_batter"].astype(int)
    df["outcome"] = outcome_label(df)
    return df


def fit(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> lgb.LGBMClassifier:
    """Pick the tree count on the validation season, then refit on train+valid."""
    probe = lgb.LGBMClassifier(**PARAMS)
    probe.fit(train[features], train["outcome"],
              eval_set=[(valid[features], valid["outcome"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    best = probe.best_iteration_

    full = pd.concat([train, valid])
    model = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": best})
    model.fit(full[features], full["outcome"])
    # Validation-season log loss of the probe model (before the refit saw that season).
    model.valid_logloss_ = probe.best_score_["valid_0"]["multi_logloss"]
    return model


def ascii_importance(model: lgb.LGBMClassifier, width: int = 40) -> str:
    gain = pd.Series(model.booster_.feature_importance("gain"), index=model.feature_name_)
    share = (gain / (gain.sum() + SM_EPS)).sort_values(ascending=False)
    lines = []
    for name, s in share.items():
        bar = "#" * max(1, round(s * width / share.iloc[0]))
        lines.append(f"  {name:<30} {bar:<{width}} {100 * s:5.1f}%")
    return "\n".join(lines)


def main() -> None:
    df = prepare(pd.read_parquet(DATA_PATH))

    test = df[df["season"] == TEST_SEASON]
    valid = df[df["season"] == VALID_SEASON]
    train = df[df["season"] < VALID_SEASON]
    print(f"Train 2023-24: {len(train):,} balls | Validation 2025: {len(valid):,} | Test 2026: {len(test):,}\n")

    model = fit(train, valid, FEATURES)
    classes = list(model.classes_)
    probs = model.predict_proba(test[FEATURES])
    model_loss = log_loss(test["outcome"], probs, labels=classes)

    # Baseline: training class frequencies for every ball.
    freq = pd.concat([train, valid])["outcome"].value_counts(normalize=True).reindex(classes)
    base_loss = log_loss(test["outcome"], np.tile(freq.to_numpy(), (len(test), 1)), labels=classes)

    # Ablation: same model without the dot-ball pressure feature.
    no_dots = [f for f in FEATURES if f != "rolling_12_ball_dot_pct"]
    ablation = fit(train, valid, no_dots)
    ablation_loss = log_loss(test["outcome"], ablation.predict_proba(test[no_dots]), labels=classes)

    print("=" * 70)
    print(f"Test log loss on {TEST_SEASON} (lower is better)")
    print("=" * 70)
    print(f"  Validation log loss ({VALID_SEASON}, picks tree count)  {model.valid_logloss_:.4f}")
    print(f"  Baseline (class frequencies)        {base_loss:.4f}")
    print(f"  Model without dot-ball pressure     {ablation_loss:.4f}")
    print(f"  Full model ({model.n_estimators} trees)             {model_loss:.4f}")
    print(f"\n  Improvement over baseline:          {100 * (base_loss - model_loss) / (base_loss + SM_EPS):.2f}%")
    print(f"  Log loss reduction from rolling_12_ball_dot_pct: {ablation_loss - model_loss:+.4f} "
          f"(positive = the feature helps; gains under ~0.002 may be noise)\n")

    print("Calibration on 2026: average predicted probability vs actual frequency")
    actual = test["outcome"].value_counts(normalize=True).reindex(classes).fillna(0)
    calib = pd.DataFrame({"predicted_%": 100 * probs.mean(axis=0), "actual_%": 100 * actual.to_numpy()},
                         index=classes).reindex(CLASSES)
    print(calib.to_string(float_format=lambda x: f"{x:6.2f}"), "\n")

    print("Feature importance (share of total gain)")
    print(ascii_importance(model), "\n")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model to {MODEL_PATH} (classes: {classes}, features: {model.feature_name_})")


if __name__ == "__main__":
    main()
