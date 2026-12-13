"""Exact tree SHAP explanations turned into plain-English reason codes."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = {
    "usage_trend_90d": ("usage trend (90d)", lambda v: f"{v:+.0%}"),
    "days_since_login": ("days since last login", lambda v: f"{v:.0f}"),
    "logins_30d": ("logins (30d)", lambda v: f"{v:.0f}"),
    "logins_per_seat": ("logins per seat", lambda v: f"{v:.1f}"),
    "features_adopted": ("features adopted", lambda v: f"{v:.0f}"),
    "payment_failures_6m": ("failed payments (6m)", lambda v: f"{v:.0f}"),
    "support_tickets_90d": ("support tickets (90d)", lambda v: f"{v:.0f}"),
    "tenure_months": ("tenure", lambda v: f"{v:.0f} mo"),
    "csat": ("CSAT", lambda v: "n/a" if np.isnan(v) else f"{v:.0f}/5"),
    "discount_pct": ("current discount", lambda v: f"{v:.0f}%"),
    "seats": ("seats", lambda v: f"{v:.0f}"),
    "mrr": ("MRR", lambda v: f"${v:,.0f}"),
    "log_revenue": ("revenue", lambda v: f"${np.expm1(v):,.0f}"),
    "revenue_per_seat": ("revenue per seat", lambda v: f"${v:,.0f}"),
}


def pretty(feature: str, value: float) -> str:
    if "=" in feature:
        col, lvl = feature.split("=", 1)
        return f"{col.replace('_', ' ')}: {lvl}" if value >= 0.5 else f"{col.replace('_', ' ')} not {lvl}"
    name, fmt = LABELS.get(feature, (feature.replace("_", " "), lambda v: f"{v:,.2f}"))
    try:
        return f"{name} {fmt(float(value))}"
    except Exception:
        return f"{name} {value}"


def tree_shap(model, X: pd.DataFrame) -> np.ndarray:
    """Exact path-dependent TreeSHAP (log-odds for classifiers)."""
    import shap

    vals = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values(X, check_additivity=False)
    return np.asarray(vals[1] if isinstance(vals, list) else vals)


def distill(predict, X_train: pd.DataFrame, seed: int = 0):
    """Explanation surrogate: a single gradient-boosted tree ensemble trained to reproduce any learner's
    effect estimates. Returns the surrogate and its fidelity (R^2 on held-out rows)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score

    target = predict(X_train)
    n = len(X_train)
    idx = np.random.default_rng(seed).permutation(n)
    a, b = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    sur = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=20,
                                        random_state=seed).fit(X_train.iloc[a], target[a])
    fid = r2_score(target[b], sur.predict(X_train.iloc[b]))
    return sur.fit(X_train, target), float(fid)


def reason_codes(shap_values: np.ndarray, X: pd.DataFrame, k: int = 3, sign: int = 1) -> list[list[str]]:
    """Top-k features pushing the prediction in the direction `sign` for each row."""
    out, cols = [], X.columns.to_numpy()
    base = np.array([c.split("=", 1)[0] for c in cols])
    is_dummy = np.array(["=" in c for c in cols])
    vals = X.to_numpy()
    for i in range(len(X)):
        s = sign * shap_values[i]
        reasons, seen = [], set()
        for j in np.argsort(-s):
            if s[j] <= 0 or len(reasons) == k:
                break
            if base[j] in seen or (is_dummy[j] and vals[i, j] < 0.5):
                continue  # one reason per original field; "is not X" is never a useful reason
            seen.add(base[j])
            reasons.append(pretty(cols[j], vals[i, j]))
        out.append(reasons)
    return out


def global_importance(shap_values: np.ndarray, columns, k: int = 12) -> list[dict]:
    imp = np.abs(shap_values).mean(0)
    order = np.argsort(-imp)[:k]
    label = lambda c: c.replace("_", " ").replace("=", ": ") if "=" in c else LABELS.get(c, (c.replace("_", " "),))[0]
    return [{"feature": columns[j], "label": label(columns[j]), "importance": float(imp[j])} for j in order]
