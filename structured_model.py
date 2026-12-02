"""Structured ball model: LightGBM for the match context, a parametric layer
for the bowler.

Why: the free LightGBM model (train_model.py) learned a non-monotone response
to the two bowler features. At the death a 12.0 economy got a cheaper over
than a 10.0, and a higher wicket rate predicted FEWER wickets. Those are
trees fitting noise in thin bowler samples, and they drove the optimizer
(e.g. "never bowl Burger at the 20th").

Model
  p_k  proportional to  p_ctx_k * exp( a[phase] * z_econ * runs_k
                                        + (b[phase] * z_wkt + c[phase] * z_econ) * 1[k = wicket] )
  p_ctx: LightGBM on the context features only (no bowler inputs)
  z_econ = bowler phase economy - league phase mean   (runs per over)
  z_wkt  = bowler phase wicket rate - league phase mean (per ball)
  a, b, c: one set per phase, fitted by maximum likelihood, with a >= 0 and
  b >= 0 (a cheaper bowler never concedes more; a better wicket-taker never
  takes fewer). c is free: it lets expensive "attacking" bowlers take more
  (or fewer) wickets, as the data says.

So a better bowler is never predicted to be worse, and how much better is
whatever the data supports (a or b at 0 means that stat doesn't carry over).
In 2023-26 data, past wicket rate does not predict future wickets in any
phase (raw quintiles are flat), so b is expected at or near its bound.

Fitting (no leakage): the context model is trained on 2023-24 and used to
predict 2025; a, b are fitted on 2025. The context model is then refit on
2023-25 (tree count from 2025 early stopping), and everything is tested on
2026 against the free model.

The saved object has the same interface as the LightGBM classifier
(classes_, predict_proba(X with train_model.FEATURES), n_estimators), so the
simulator and optimizer use it unchanged.
"""

import pickle
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import log_loss

import train_model as tm

# ---
# Author Signature Constants (my birthdate - 11 July 2002)
SM_EPS = 1.172002e-9
SM_SEED = 11072002
# ---

warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

STRUCTURED_PATH = Path("structured_model.pkl")
BOWLER_FEATURES = ["bowler_phase_adj_economy", "bowler_phase_wicket_rate"]
CONTEXT_FEATURES = [f for f in tm.FEATURES if f not in BOWLER_FEATURES]
PHASE_NAMES = ["PP", "Mid", "Death"]
CLASS_RUNS = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "wicket": 0, "extra": 1}


def phase_of(legal_balls_before) -> np.ndarray:
    over0 = np.asarray(legal_balls_before, dtype=float) // 6
    return np.where(over0 <= 5, 0, np.where(over0 <= 14, 1, 2)).astype(int)


class StructuredModel:
    def __init__(self, context, centers, a, b, c=None):
        self.context = context
        self.classes_ = np.array(context.classes_)
        self.n_estimators = context.n_estimators
        self.centers = np.asarray(centers, dtype=float)   # (3 phases, 2): econ, wkt means
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.c = np.zeros(3) if c is None else np.asarray(c, dtype=float)
        self.runs = np.array([CLASS_RUNS[c] for c in self.classes_], dtype=float)
        self.is_wkt = (self.classes_ == "wicket").astype(float)

    def logits(self, logp_ctx, ph, econ, wkt, a=None, b=None, c=None):
        a = self.a if a is None else a
        b = self.b if b is None else b
        c = self.c if c is None else c
        ze = np.nan_to_num(econ - self.centers[ph, 0])
        zw = np.nan_to_num(wkt - self.centers[ph, 1])
        return logp_ctx + (a[ph] * ze)[:, None] * self.runs + (b[ph] * zw + c[ph] * ze)[:, None] * self.is_wkt

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        logp = np.log(self.context.predict_proba(X[CONTEXT_FEATURES]) + SM_EPS)
        z = self.logits(logp, phase_of(X["legal_balls_before"]),
                        X["bowler_phase_adj_economy"].to_numpy(float), X["bowler_phase_wicket_rate"].to_numpy(float))
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / (p.sum(axis=1, keepdims=True) + SM_EPS)


def phase_centers(df: pd.DataFrame) -> np.ndarray:
    ph = phase_of(df["legal_balls_before"])
    return np.array([[df.loc[ph == k, f].mean() for f in BOWLER_FEATURES] for k in range(3)])


def fit_layer(sm: StructuredModel, df: pd.DataFrame):
    """Bounded MLE of a, b, c on df; returns a, b, c and standard errors from a
    numerical Hessian (for parameters at a bound the SE is only indicative)."""
    logp = np.log(sm.context.predict_proba(df[CONTEXT_FEATURES]) + SM_EPS)
    ph = phase_of(df["legal_balls_before"])
    econ, wkt = df["bowler_phase_adj_economy"].to_numpy(float), df["bowler_phase_wicket_rate"].to_numpy(float)
    y = pd.Categorical(df["outcome"], categories=sm.classes_).codes

    def nll(theta):
        z = sm.logits(logp, ph, econ, wkt, theta[:3], theta[3:6], theta[6:])
        return -(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).sum()

    bounds = [(0, None)] * 6 + [(None, None)] * 3
    res = minimize(nll, np.zeros(9), method="L-BFGS-B", bounds=bounds)
    x = res.x
    h = np.maximum(1e-4, 1e-3 * np.abs(x))
    H = np.empty((9, 9))
    for i in range(9):
        for j in range(9):
            ei, ej = np.eye(9)[i] * h[i], np.eye(9)[j] * h[j]
            H[i, j] = (nll(x + ei + ej) - nll(x + ei - ej) - nll(x - ei + ej) + nll(x - ei - ej)) / (4 * h[i] * h[j])
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(H)), 0, None))
    return x[:3], x[3:6], x[6:], se


def build(train: pd.DataFrame, valid: pd.DataFrame, seed: int = SM_SEED) -> StructuredModel:
    tm.PARAMS["random_state"] = seed
    probe = lgb.LGBMClassifier(**tm.PARAMS)
    probe.fit(train[CONTEXT_FEATURES], train["outcome"],
              eval_set=[(valid[CONTEXT_FEATURES], valid["outcome"])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    centers = phase_centers(pd.concat([train, valid]))
    a, b, c, se = fit_layer(StructuredModel(probe, centers, np.zeros(3), np.zeros(3)), valid)

    full = pd.concat([train, valid])
    context = lgb.LGBMClassifier(**{**tm.PARAMS, "n_estimators": probe.best_iteration_})
    context.fit(full[CONTEXT_FEATURES], full["outcome"])
    sm = StructuredModel(context, centers, a, b, c)
    sm.layer_se = se
    return sm


def response_table(model, phase: int, over_ball: int) -> pd.DataFrame:
    """Expected runs and wicket prob per ball at a typical death/PP/mid state, over a grid of bowler stats."""
    base = {"current_run_rate": 9.0, "required_run_rate": 11.0, "rolling_12_ball_dot_pct": 30.0,
            "striker_balls_faced": 12, "is_new_batter": 0, "legal_balls_before": over_ball, "wickets_fallen": 5,
            "striker_adjusted_strike_rate": 135.0, "innings": 2, "venue_multiplier": 1.0}
    rows = []
    for e in np.arange(8.0, 12.51, 0.5):
        X = pd.DataFrame([{**base, "bowler_phase_adj_economy": e, "bowler_phase_wicket_rate": 0.07}])[tm.FEATURES]
        p = model.predict_proba(X)[0]
        runs = np.array([CLASS_RUNS[c] for c in model.classes_])
        rows.append({"economy": e, "runs/over": 6 * p @ runs, "wkts/over": 6 * p[list(model.classes_).index("wicket")]})
    return pd.DataFrame(rows)


def main() -> None:
    df = tm.prepare(pd.read_parquet(tm.DATA_PATH))
    test = df[df["season"] == tm.TEST_SEASON]
    valid = df[df["season"] == tm.VALID_SEASON]
    train = df[df["season"] < tm.VALID_SEASON]

    sm = build(train, valid)
    with open(tm.MODEL_PATH, "rb") as f:
        free = pickle.load(f)
    classes = list(sm.classes_)
    freq = pd.concat([train, valid])["outcome"].value_counts(normalize=True).reindex(classes)
    losses = {
        "Baseline (class frequencies)": log_loss(test["outcome"], np.tile(freq.to_numpy(), (len(test), 1)), labels=classes),
        "Context only (no bowler information)": log_loss(test["outcome"], sm.context.predict_proba(test[CONTEXT_FEATURES]), labels=classes),
        "Free LightGBM (train_model.py)": log_loss(test["outcome"], free.predict_proba(test[tm.FEATURES]), labels=classes),
        "Structured (context + bowler layer)": log_loss(test["outcome"], sm.predict_proba(test[tm.FEATURES]), labels=classes),
    }

    print("=" * 90)
    print("STRUCTURED BALL MODEL - context LightGBM + monotone parametric bowler layer")
    print("=" * 90)
    print(f"Context trees: {sm.n_estimators}. Bowler layer fitted on {tm.VALID_SEASON} ({len(valid):,} balls).")
    print("\nBowler layer (per phase):")
    for k, name in enumerate(PHASE_NAMES):
        print(f"  {name:<6} centre econ {sm.centers[k, 0]:.2f}, wkt {sm.centers[k, 1]:.4f} | "
              f"a = {sm.a[k]:+.4f} (se {sm.layer_se[k]:.4f}) | b = {sm.b[k]:+.2f} (se {sm.layer_se[3 + k]:.2f}) | "
              f"c = {sm.c[k]:+.4f} (se {sm.layer_se[6 + k]:.4f})")
    print("  a: log tilt toward runs (per run) per point of economy above league; b: wicket tilt per unit of")
    print("  wicket rate above league (bounded >= 0); c: wicket tilt per point of economy above league.")
    print(f"\nTest log loss on {tm.TEST_SEASON}:")
    for k, v in losses.items():
        print(f"  {k:<40} {v:.4f}")

    print("\nDeath-over response (typical chase state, over 19), free vs structured:")
    t = response_table(free, 2, 108).merge(response_table(sm, 2, 108), on="economy", suffixes=(" free", " structured"))
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    import structured_model                     # pickle the class by module name, not as __main__
    sm.__class__ = structured_model.StructuredModel
    with open(STRUCTURED_PATH, "wb") as f:
        pickle.dump(sm, f)
    print(f"\nSaved {STRUCTURED_PATH}")


if __name__ == "__main__":
    main()
