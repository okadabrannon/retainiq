"""Heterogeneous treatment effects: who does the offer actually change?

tau(x) = P(churn | x, no offer) - P(churn | x, offer)   (positive = the offer saves the customer)

Four meta-learners compete and are judged on held-out Qini:
  S-learner   one model with the treatment flag as a feature
  T-learner   separate outcome models per arm
  X-learner   Kunzel et al. (2019): impute individual effects across arms, regress, blend by propensity
  DR-learner  Kennedy (2020): cross-fitted doubly-robust pseudo-outcomes regressed on X
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from .risk import gbm_classifier


def gbm_regressor(seed: int = 0, **kw) -> HistGradientBoostingRegressor:
    p = dict(learning_rate=0.04, max_iter=300, max_leaf_nodes=11, min_samples_leaf=150, l2_regularization=3.0,
             early_stopping=True, validation_fraction=0.15, n_iter_no_change=25, random_state=seed)
    return HistGradientBoostingRegressor(**(p | kw))


def _p(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


class SLearner:
    name = "S-learner"

    def fit(self, X, t, y, seed=0):
        self.m = gbm_classifier(seed, min_samples_leaf=80).fit(X.assign(_t=t), y)
        return self

    def effect(self, X):
        return _p(self.m, X.assign(_t=0)) - _p(self.m, X.assign(_t=1))


class TLearner:
    name = "T-learner"

    def fit(self, X, t, y, seed=0):
        self.m0 = gbm_classifier(seed, min_samples_leaf=80).fit(X[t == 0], y[t == 0])
        self.m1 = gbm_classifier(seed + 1, min_samples_leaf=80).fit(X[t == 1], y[t == 1])
        return self

    def mu(self, X):
        return _p(self.m0, X), _p(self.m1, X)

    def effect(self, X):
        m0, m1 = self.mu(X)
        return m0 - m1


class XLearner(TLearner):
    name = "X-learner"

    def fit(self, X, t, y, seed=0):
        super().fit(X, t, y, seed)
        X1, X0 = X[t == 1], X[t == 0]
        d1 = _p(self.m0, X1) - y[t == 1]          # treated: what churn would have been - what happened
        d0 = y[t == 0] - _p(self.m1, X0)          # control: what happened - what churn would have been under offer
        self.g1 = gbm_regressor(seed).fit(X1, d1)
        self.g0 = gbm_regressor(seed + 1).fit(X0, d0)
        self.e = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(max_iter=2000, C=0.1)).fit(X, t)
        return self

    def effect(self, X):
        e = np.clip(self.e.predict_proba(X)[:, 1], 0.05, 0.95)
        return e * self.g0.predict(X) + (1 - e) * self.g1.predict(X)



class DRLearner:
    name = "DR-learner"

    def fit(self, X, t, y, seed=0, folds: int = 5):
        X, t, y = X.reset_index(drop=True), np.asarray(t), np.asarray(y)
        phi = np.zeros(len(y))
        e_hat = float(t.mean())  # randomized campaign: the propensity is known up to sampling noise
        for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, 2 * t + y)):
            m0 = gbm_classifier(seed + k, min_samples_leaf=80).fit(X.iloc[a][t[a] == 0], y[a][t[a] == 0])
            m1 = gbm_classifier(seed + k + 50, min_samples_leaf=80).fit(X.iloc[a][t[a] == 1], y[a][t[a] == 1])
            mu0, mu1 = _p(m0, X.iloc[b]), _p(m1, X.iloc[b])
            tb, yb = t[b], y[b]
            # doubly-robust score for E[Y0 - Y1 | x]
            phi[b] = (mu0 - mu1) + (1 - tb) * (yb - mu0) / (1 - e_hat) - tb * (yb - mu1) / e_hat
        self.g = gbm_regressor(seed, min_samples_leaf=250, l2_regularization=5.0).fit(X, phi)
        return self

    def effect(self, X):
        return self.g.predict(X)


LEARNERS = [SLearner, TLearner, XLearner, DRLearner]


def qini(score: np.ndarray, t: np.ndarray, y: np.ndarray, points: int = 101) -> dict:
    """Qini curve in retained customers. Outcome y = churned, so 'retained' = 1 - y.

    Q(k) = R_T(k) - R_C(k) * N_T(k) / N_C(k), scaled by N, evaluated on a grid of targeting fractions.
    Coefficient = area between the curve and the random-targeting line."""
    order = np.argsort(-score, kind="stable")
    t, r = np.asarray(t)[order], 1 - np.asarray(y)[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    rt, rc = np.cumsum(t * r), np.cumsum((1 - t) * r)
    q = rt - rc * np.divide(nt, nc, out=np.zeros_like(nt, dtype=float), where=nc > 0)
    n = len(t)
    grid = np.linspace(0, 1, points)
    idx = np.clip((grid * n).astype(int) - 1, 0, n - 1)
    curve = np.where(grid == 0, 0, q[idx] / n)
    rand = grid * curve[-1]
    area = float(np.trapezoid(curve - rand, grid)) if hasattr(np, "trapezoid") else float(np.trapz(curve - rand, grid))
    k = max(1, int(0.2 * n))
    top_t, top_c = t[:k] == 1, t[:k] == 0
    top20 = float(r[:k][top_t].mean() - r[:k][top_c].mean()) if top_t.any() and top_c.any() else float("nan")
    ate = float(r[t == 1].mean() - r[t == 0].mean())
    return {"grid": grid, "curve": curve, "random": rand, "coef": area, "uplift_top20": top20, "ate": ate}


class Calibrated:
    """Linear uplift calibration: regress doubly-robust pseudo-outcomes on predicted effects (held-out),
    tau_cal = a + b * tau. A slope below 1 means the raw learner is over-confident and gets shrunk."""

    def __init__(self, learner, a: float, b: float):
        self.learner, self.a, self.b = learner, a, b
        self.name = learner.name

    def effect(self, X):
        return self.a + self.b * self.learner.effect(X)


def dr_pseudo(X, t, y, nuisance: "TLearner") -> np.ndarray:
    mu0, mu1 = nuisance.mu(X)
    e = float(np.mean(t))
    t, y = np.asarray(t), np.asarray(y)
    return (mu0 - mu1) + (1 - t) * (y - mu0) / (1 - e) - t * (y - mu1) / e


def calibrate(learner, X_va, phi_va) -> Calibrated:
    tau = learner.effect(X_va)
    v = np.var(tau)
    b = float(np.clip(np.cov(tau, phi_va)[0, 1] / v, 0.0, 1.5)) if v > 1e-12 else 0.0
    a = float(np.mean(phi_va) - b * np.mean(tau))
    return Calibrated(learner, a, b)


class Ensemble:
    """Average of the calibrated learners. The spread between them is a cheap but useful measure of
    epistemic uncertainty: where four different estimators disagree, the data are thin."""

    name = "Ensemble (S+T+X+DR)"

    def __init__(self, learners: dict):
        self.learners = learners

    def components(self, X) -> np.ndarray:
        return np.column_stack([m.effect(X) for m in self.learners.values()])

    def effect(self, X):
        return self.components(X).mean(1)

    def effect_with_sd(self, X):
        c = self.components(X)
        return c.mean(1), c.std(1)


@dataclass
class UpliftResult:
    best: object
    scores: pd.DataFrame          # per learner: val qini, test qini, test top-20% uplift
    curves: dict                  # learner -> test qini curve
    ate: float
    learners: dict = None         # every calibrated learner, by name


def fit_uplift(X_tr, t_tr, y_tr, X_va, t_va, y_va, X_te, t_te, y_te, seed: int = 0) -> UpliftResult:
    rows, curves, fitted = [], {}, {}
    nuisance = TLearner().fit(X_tr, np.asarray(t_tr), np.asarray(y_tr), seed=seed + 99)
    phi_va = dr_pseudo(X_va, t_va, y_va, nuisance)
    for L in LEARNERS:
        raw = L().fit(X_tr, np.asarray(t_tr), np.asarray(y_tr), seed=seed)
        m = calibrate(raw, X_va, phi_va)
        qv = qini(m.effect(X_va), t_va, y_va)
        qt = qini(m.effect(X_te), t_te, y_te)
        rows.append({"learner": m.name, "qini_val": qv["coef"], "qini_test": qt["coef"],
                     "uplift_top20_test": qt["uplift_top20"], "calib_slope": m.b, "calib_intercept": m.a})
        curves[m.name] = qt
        fitted[m.name] = m
    ens = Ensemble(fitted)
    qv, qt = qini(ens.effect(X_va), t_va, y_va), qini(ens.effect(X_te), t_te, y_te)
    rows.append({"learner": ens.name, "qini_val": qv["coef"], "qini_test": qt["coef"],
                 "uplift_top20_test": qt["uplift_top20"], "calib_slope": np.nan, "calib_intercept": np.nan})
    curves[ens.name] = qt
    scores = pd.DataFrame(rows)
    scores["selected"] = scores.learner == ens.name
    return UpliftResult(ens, scores, curves, qt["ate"], fitted)
