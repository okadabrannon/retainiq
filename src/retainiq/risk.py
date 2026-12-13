"""Churn risk: P(churn within the window | no intervention), calibrated, benchmarked against logistic regression."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def gbm_classifier(seed: int = 0, **kw) -> HistGradientBoostingClassifier:
    p = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0,
             early_stopping=True, validation_fraction=0.15, n_iter_no_change=25, random_state=seed)
    return HistGradientBoostingClassifier(**(p | kw))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error on equal-frequency bins, plus the reliability table."""
    order = np.argsort(p)
    rows, err = [], 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk) == 0:
            continue
        mp, my = float(p[chunk].mean()), float(y[chunk].mean())
        rows.append({"predicted": mp, "observed": my, "n": int(len(chunk))})
        err += len(chunk) / len(p) * abs(mp - my)
    return float(err), rows


@dataclass
class RiskModel:
    model: CalibratedClassifierCV
    explainer_model: HistGradientBoostingClassifier
    metrics: dict
    reliability: list[dict]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


def fit_risk(X_tr, y_tr, X_te, y_te, seed: int = 0) -> RiskModel:
    """Trained on the control arm only, so 'risk' means risk if we do nothing."""
    cal = CalibratedClassifierCV(gbm_classifier(seed), method="isotonic", cv=5).fit(X_tr, y_tr)
    plain = gbm_classifier(seed).fit(X_tr, y_tr)  # same learner, uncalibrated: used for exact tree explanations
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    base.fit(X_tr, y_tr)
    p, pb = cal.predict_proba(X_te)[:, 1], base.predict_proba(X_te)[:, 1]
    e, rel = ece(np.asarray(y_te), p)
    eb, _ = ece(np.asarray(y_te), pb)
    y = np.asarray(y_te)
    k = max(1, int(0.1 * len(p)))
    top = np.argsort(-p)[:k]
    metrics = {
        "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p), "ece": e,
        "auc_logit": roc_auc_score(y, pb), "pr_auc_logit": average_precision_score(y, pb), "ece_logit": eb,
        "base_rate": float(y.mean()), "lift_top10": float(y[top].mean() / y.mean()), "n_test": int(len(y)),
    }
    return RiskModel(cal, plain, metrics, rel)
