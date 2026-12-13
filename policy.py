"""From predictions to decisions: expected profit per customer, segments, and off-policy evaluation.

Economics of one offer to one customer:
    value_save   margin x revenue x expected remaining lifetime (months) given the customer stays
    cost         offer cost paid by everyone who stays while on the offer (including those who would
                 have stayed anyway) + a fixed contact cost
    E[profit]    = tau x value_save  -  (1 - p_churn_if_offered) x offer_cost  -  contact_cost

Policies are evaluated on the held-out part of the randomized campaign with a doubly-robust off-policy
estimator, so every dollar figure estimates what that targeting rule would actually have earned.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Economics:
    margin: float = 0.80
    offer_months: int = 3
    offer_discount: float = 0.20
    contact_cost: float = 8.0
    lifetime_cap_months: int = 24
    uncertainty_penalty: float = 1.0   # rank on tau - k * sd(learners): don't bet big money on thin evidence

    def offer_cost(self, revenue):
        return np.asarray(revenue) * self.offer_months * self.offer_discount


def value_of_save(revenue, survival: np.ndarray, econ: Economics, window_months: int = 3) -> np.ndarray:
    """Margin on expected lifetime for a customer who makes it through the churn window."""
    S = survival[:, : econ.lifetime_cap_months]
    s_w = S[:, window_months - 1: window_months].clip(1e-6)
    remaining = (S[:, window_months:] / s_w).sum(1)
    return np.asarray(revenue) * econ.margin * (window_months + remaining)


def expected_profit(tau, p_churn_ctrl, value, revenue, econ: Economics) -> np.ndarray:
    p_treat = np.clip(p_churn_ctrl - tau, 0, 1)
    return tau * value - (1 - p_treat) * econ.offer_cost(revenue) - econ.contact_cost


def segment(risk, tau, risk_cut: float, persuade_cut: float = 0.03, harm_cut: float = -0.01) -> np.ndarray:
    return np.select(
        [tau >= persuade_cut, tau <= harm_cut, risk >= risk_cut],
        ["Persuadable", "Sleeping dog", "Lost cause"], "Sure thing")


def realized_reward(t, y, value, revenue, econ: Economics) -> np.ndarray:
    """What each campaign customer actually generated under the action they actually received."""
    t, stay = np.asarray(t), 1 - np.asarray(y)
    treated = stay * (value - econ.offer_cost(revenue)) - econ.contact_cost
    return np.where(t == 1, treated, stay * value)


def reward_model(p_churn_ctrl, tau, value, revenue, econ: Economics) -> tuple[np.ndarray, np.ndarray]:
    """Model-predicted reward under each action (the direct-method part of the doubly-robust estimator)."""
    p1 = np.clip(p_churn_ctrl - tau, 0, 1)
    mu1 = (1 - p1) * (value - econ.offer_cost(revenue)) - econ.contact_cost
    mu0 = (1 - np.asarray(p_churn_ctrl)) * value
    return mu0, mu1


def policy_value(target: np.ndarray, t, reward, e: float, mu0=None, mu1=None) -> float:
    """Mean reward per customer if exactly the `target` customers get the offer.

    Doubly robust (Dudik et al. 2011) when reward-model predictions are given: the model's prediction
    for the chosen action, corrected by the IPW-weighted residual on customers whose actual action
    matched. Unbiased if either the propensity or the reward model is right, and far lower variance
    than plain IPW when customer values are heavy-tailed. Falls back to self-normalized IPW."""
    t, target = np.asarray(t), np.asarray(target)
    match = target == t
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    if mu0 is None:
        ww = np.where(match, w, 0.0)
        return float(np.sum(ww * reward) / np.sum(ww))
    mu_pi = np.where(target == 1, mu1, mu0)
    mu_obs = np.where(t == 1, mu1, mu0)
    return float(np.mean(mu_pi + match * w * (reward - mu_obs)))


def budget_curves(scores: dict[str, np.ndarray], t, reward, mu0=None, mu1=None, points: int = 51) -> dict:
    """Incremental profit per customer vs targeting nobody, as the targeted share grows."""
    e = float(np.mean(t))
    n = len(reward)
    pv = lambda target: policy_value(target, t, reward, e, mu0, mu1)
    base = pv(np.zeros(n, int))
    grid = np.linspace(0, 1, points)
    out = {"grid": grid.tolist()}
    for name, s in scores.items():
        order = np.argsort(-s, kind="stable")
        vals = []
        for g in grid:
            target = np.zeros(n, int)
            target[order[: int(round(g * n))]] = 1
            vals.append(pv(target) - base)
        out[name] = vals
    return out


def bootstrap_gap(score_a, score_b, k: int, t, reward, mu0=None, mu1=None, reps: int = 400,
                  seed: int = 0) -> tuple[float, float, float]:
    """Mean and 90% interval of [value(policy A) - value(policy B)] at the same budget k."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t)
    n, gaps = len(t), []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        e = t[i].mean()
        ta = np.zeros(n, int); ta[np.argsort(-score_a[i])[:k]] = 1
        tb = np.zeros(n, int); tb[np.argsort(-score_b[i])[:k]] = 1
        m0, m1 = (None, None) if mu0 is None else (mu0[i], mu1[i])
        gaps.append(policy_value(ta, t[i], reward[i], e, m0, m1) - policy_value(tb, t[i], reward[i], e, m0, m1))
    g = np.array(gaps)
    return float(g.mean()), float(np.quantile(g, 0.05)), float(np.quantile(g, 0.95))


def targeted_effect(selected: np.ndarray, t, y, revenue, reps: int = 500, seed: int = 0) -> dict:
    """What the offer actually did inside a selected group, measured on the randomized campaign.

    churn_cut      control churn rate - treated churn rate (percentage points), with standard error
    mrr_per_offer  retained MRR per offered customer minus retained MRR per untreated customer,
                   with a bootstrap 90% interval
    """
    sel = np.asarray(selected, bool)
    t, y, m = np.asarray(t)[sel], np.asarray(y)[sel], np.asarray(revenue, float)[sel]
    c, tr = t == 0, t == 1
    cut = y[c].mean() - y[tr].mean()
    se = np.sqrt(y[c].var(ddof=1) / c.sum() + y[tr].var(ddof=1) / tr.sum())
    kept = m * (1 - y)
    mrr = kept[tr].mean() - kept[c].mean()
    rng = np.random.default_rng(seed)
    ic, it = np.nonzero(c)[0], np.nonzero(tr)[0]
    boots = [kept[rng.choice(it, len(it))].mean() - kept[rng.choice(ic, len(ic))].mean() for _ in range(reps)]
    return {"n": int(sel.sum()), "churn_cut": float(cut), "churn_cut_se": float(se), "saves_per_1000": float(cut * 1000),
            "mrr_per_offer": float(mrr), "mrr_lo": float(np.quantile(boots, 0.05)), "mrr_hi": float(np.quantile(boots, 0.95))}


def revenue_qini(score: np.ndarray, t, y, revenue, points: int = 51) -> np.ndarray:
    """Qini curve in retained MRR: incremental MRR kept (per customer in the population) when the top
    share of customers by `score` receive the offer, estimated from the randomized campaign."""
    order = np.argsort(-score, kind="stable")
    t, kept = np.asarray(t)[order], (np.asarray(revenue, float) * (1 - np.asarray(y)))[order]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    kt, kc = np.cumsum(t * kept), np.cumsum((1 - t) * kept)
    q = kt - kc * np.divide(nt, nc, out=np.zeros_like(nt, dtype=float), where=nc > 0)
    n = len(t)
    grid = np.linspace(0, 1, points)
    idx = np.clip((grid * n).astype(int) - 1, 0, n - 1)
    return np.where(grid == 0, 0, q[idx] / n)


def oracle_benchmark(scored: pd.DataFrame, truth: pd.DataFrame, econ: Economics, id_col: str, revenue_col: str) -> dict:
    """Simulation-only: with true churn risk and true uplift known, how much of the best achievable profit
    does each targeting rule capture? (Customer value comes from the fitted survival model for every rule,
    so the comparison isolates who gets targeted.)"""
    d = scored.merge(truth, on=id_col)
    rev, val = d[revenue_col].to_numpy(), d.value_of_save.to_numpy()
    true_profit = expected_profit(d.true_uplift.to_numpy(), d.true_churn_risk.to_numpy(), val, rev, econ)
    best = true_profit[true_profit > 0].sum()
    k = int((d.expected_profit > 0).sum())
    take = lambda score: true_profit[np.argsort(-np.asarray(score))[:k]].sum()
    rules = {"retainiq": take(d.expected_profit), "churn risk": take(d.churn_risk),
             "uplift only": take(d.uplift), "random": float(np.mean([take(np.random.default_rng(i).random(len(d))) for i in range(20)])),
             "everyone": true_profit.sum()}
    return {"oracle_profit": float(best), "k": k, "n": int(len(d)),
            "profit": {r: float(v) for r, v in rules.items()},
            "capture": {r: float(v / best) for r, v in rules.items()},
            "tau_corr": float(np.corrcoef(d.uplift, d.true_uplift)[0, 1]),
            "risk_corr": float(np.corrcoef(d.churn_risk, d.true_churn_risk)[0, 1])}
