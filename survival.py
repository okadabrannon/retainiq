"""Customer lifetime: discrete-time hazard model (person-period expansion + gradient boosting).

Each customer contributes one row per 30-day period they were observed. A classifier learns the monthly
hazard h(m | x); survival is S(m) = prod_{j<=m} (1 - h(j)). Right-censoring is handled exactly: a censored
customer simply stops contributing rows. Beyond the observed horizon the last hazard is held constant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .risk import gbm_classifier

PERIOD = 30


def person_period(X: pd.DataFrame, duration, event, horizon: int) -> tuple[pd.DataFrame, np.ndarray]:
    dur, ev = np.asarray(duration), np.asarray(event)
    n_per = np.minimum(np.ceil(dur / PERIOD).astype(int), horizon).clip(1)
    rows = np.repeat(np.arange(len(dur)), n_per)
    period = np.concatenate([np.arange(k) for k in n_per])
    last = period == (n_per[rows] - 1)
    churned_in_window = ev[rows].astype(bool) & (dur[rows] <= horizon * PERIOD)
    y = (last & churned_in_window).astype(int)
    Xp = X.iloc[rows].reset_index(drop=True).assign(_period=period)
    return Xp, y


@dataclass
class SurvivalModel:
    model: object
    horizon: int
    metrics: dict

    def hazards(self, X: pd.DataFrame, months: int = 36) -> np.ndarray:
        n = len(X)
        H = np.empty((n, months))
        for m in range(min(months, self.horizon)):
            H[:, m] = self.model.predict_proba(X.assign(_period=m))[:, 1]
        H[:, self.horizon:] = H[:, [self.horizon - 1]]
        return np.clip(H, 1e-5, 0.999)

    def survival(self, X: pd.DataFrame, months: int = 36) -> np.ndarray:
        return np.cumprod(1 - self.hazards(X, months), axis=1)


def kaplan_meier(duration, event, times) -> np.ndarray:
    d, e = np.asarray(duration, float), np.asarray(event, int)
    out, s = [], 1.0
    uniq = np.unique(d[e == 1])
    surv_at = {}
    for u in uniq:
        at_risk = (d >= u).sum()
        s *= 1 - ((d == u) & (e == 1)).sum() / max(at_risk, 1)
        surv_at[u] = s
    keys = np.array(sorted(surv_at))
    vals = np.array([surv_at[k] for k in keys])
    for t in times:
        i = np.searchsorted(keys, t, side="right") - 1
        out.append(1.0 if i < 0 else vals[i])
    return np.array(out)


def concordance(duration, event, risk) -> float:
    """Harrell's C: among comparable pairs, how often the higher-risk customer churned first."""
    d, e, r = np.asarray(duration, float), np.asarray(event, int), np.asarray(risk, float)
    num = den = 0.0
    for i in np.nonzero(e == 1)[0]:
        later = d > d[i]
        den += later.sum()
        num += (r[i] > r[later]).sum() + 0.5 * (r[i] == r[later]).sum()
    return float(num / den) if den else float("nan")


def fit_survival(X_tr, dur_tr, ev_tr, X_te, dur_te, ev_te, horizon: int = 12, seed: int = 0) -> SurvivalModel:
    Xp, y = person_period(X_tr, dur_tr, ev_tr, horizon)
    clf = gbm_classifier(seed, min_samples_leaf=200, max_iter=300).fit(Xp, y)
    sm = SurvivalModel(clf, horizon, {})
    S = sm.survival(X_te, horizon)
    risk = 1 - S[:, -1]
    times = np.arange(1, horizon + 1) * PERIOD
    km = kaplan_meier(dur_te, ev_te, times)
    sm.metrics = {"c_index": concordance(dur_te, ev_te, risk),
                  "s12_predicted": float(S[:, -1].mean()), "s12_observed": float(km[-1]),
                  "km": km.tolist(), "predicted_curve": S.mean(0).tolist()}
    # observed survival by predicted-risk tercile: the discrimination picture
    terc = pd.qcut(risk, 3, labels=["low", "mid", "high"])
    sm.metrics["km_by_tercile"] = {str(g): kaplan_meier(np.asarray(dur_te)[terc == g], np.asarray(ev_te)[terc == g], times).tolist()
                                   for g in ["low", "mid", "high"]}
    return sm
