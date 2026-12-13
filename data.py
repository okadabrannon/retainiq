"""Schema, loading, feature matrix and splits."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Schema:
    id: str = "customer_id"
    treatment: str = "treated"
    outcome: str = "churned_90d"
    duration: str = "days_observed"
    event: str = "churn_event"
    revenue: str = "mrr"
    exclude: list[str] = field(default_factory=list)

    @property
    def reserved(self) -> set[str]:
        return {self.id, self.treatment, self.outcome, self.duration, self.event, *self.exclude}


class Featurizer:
    """One-hot categoricals (kept explicit so tree explanations stay exact), numeric passthrough with NaN,
    plus a few ratio features. Fitted columns are frozen so scoring data always lines up."""

    def __init__(self, schema: Schema, max_levels: int = 30):
        self.s, self.max_levels = schema, max_levels
        self.columns_: list[str] = []
        self.cats_: dict[str, list[str]] = {}

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.drop(columns=[c for c in self.s.reserved if c in df], errors="ignore").copy()
        if "seats" in X and "logins_30d" in X:
            X["logins_per_seat"] = X.logins_30d / X.seats.clip(lower=1)
        if self.s.revenue in X:
            X["log_revenue"] = np.log1p(X[self.s.revenue].clip(lower=0))
            if "seats" in X:
                X["revenue_per_seat"] = X[self.s.revenue] / X.seats.clip(lower=1)
        return X

    def fit(self, df: pd.DataFrame) -> "Featurizer":
        X = self._base(df)
        for c in X.columns:
            if not pd.api.types.is_numeric_dtype(X[c]):
                top = X[c].astype(str).value_counts().index[: self.max_levels]
                self.cats_[c] = list(top)
        self.columns_ = list(self.transform(df, _fitting=True).columns)
        return self

    def transform(self, df: pd.DataFrame, _fitting: bool = False) -> pd.DataFrame:
        X = self._base(df)
        parts = [X.drop(columns=list(self.cats_), errors="ignore").apply(pd.to_numeric, errors="coerce").astype(float)]
        for c, levels in self.cats_.items():
            v = X[c].astype(str) if c in X else pd.Series("", index=X.index)  # missing column -> all zeros
            parts.append(pd.DataFrame({f"{c}={lv}": (v == lv).astype(float) for lv in levels}, index=X.index))
        out = pd.concat(parts, axis=1)
        return out if _fitting else out.reindex(columns=self.columns_, fill_value=0.0)


def split(df: pd.DataFrame, schema: Schema, seed: int = 7, frac=(0.55, 0.15, 0.30)):
    """Stratified on treatment x outcome so every arm/outcome cell is represented in each split."""
    rng = np.random.default_rng(seed)
    strata = df[schema.treatment].astype(str) + "_" + df[schema.outcome].astype(str)
    idx = {"train": [], "val": [], "test": []}
    for _, g in df.groupby(strata):
        ii = rng.permutation(g.index.to_numpy())
        a, b = int(len(ii) * frac[0]), int(len(ii) * (frac[0] + frac[1]))
        idx["train"] += ii[:a].tolist(); idx["val"] += ii[a:b].tolist(); idx["test"] += ii[b:].tolist()
    return {k: df.loc[sorted(v)] for k, v in idx.items()}


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index of one feature between training and scoring data."""
    e, a = expected.dropna(), actual.dropna()
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    if not pd.api.types.is_numeric_dtype(e):
        pe = e.astype(str).value_counts(normalize=True)
        pa = a.astype(str).value_counts(normalize=True).reindex(pe.index, fill_value=0)
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        edges[0], edges[-1] = -np.inf, np.inf
        pe = pd.Series(np.histogram(e, edges)[0] / len(e))
        pa = pd.Series(np.histogram(a, edges)[0] / len(a))
    pe, pa = pe.clip(lower=1e-4), pa.clip(lower=1e-4)
    return float(((pa - pe) * np.log(pa / pe)).sum())
