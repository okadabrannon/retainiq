"""End-to-end: learn from a past randomized campaign, then score today's customers."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Featurizer, Schema, psi, split
from .explain import distill, global_importance, reason_codes, tree_shap
from .policy import (Economics, bootstrap_gap, budget_curves, expected_profit, policy_value, realized_reward,
                     oracle_benchmark, revenue_qini, reward_model, segment, targeted_effect, value_of_save)
from .risk import fit_risk
from .survival import fit_survival
from .uplift import fit_uplift


@dataclass
class Result:
    scored: pd.DataFrame
    summary: dict
    risk: object
    uplift: object
    survival: object
    curves: dict
    importance: dict
    drift: pd.DataFrame
    economics: Economics = field(default_factory=Economics)


def run(history: pd.DataFrame, current: pd.DataFrame | None = None, schema: Schema | None = None,
        econ: Economics | None = None, seed: int = 0, log=print, truth: pd.DataFrame | None = None) -> Result:
    s, econ = schema or Schema(), econ or Economics()
    current = history.copy() if current is None else current
    for c in (s.treatment, s.outcome, s.duration, s.event):
        if c not in history:
            raise ValueError(f"campaign history needs column '{c}'")
    feat = Featurizer(s).fit(history)
    parts = split(history, s, seed=7)
    X = {k: feat.transform(v) for k, v in parts.items()}
    T = {k: v[s.treatment].to_numpy() for k, v in parts.items()}
    Y = {k: v[s.outcome].to_numpy() for k, v in parts.items()}

    log("  risk model         calibrated gradient boosting on the control arm")
    c_tr, c_te = T["train"] == 0, T["test"] == 0
    risk = fit_risk(X["train"][c_tr], Y["train"][c_tr], X["test"][c_te], Y["test"][c_te], seed)

    log("  uplift             S / T / X / DR meta-learners, calibrated and ensembled")
    up = fit_uplift(X["train"], T["train"], Y["train"], X["val"], T["val"], Y["val"], X["test"], T["test"], Y["test"], seed)

    log("  survival           discrete-time hazard model, 12 monthly periods")
    tr, te = parts["train"], parts["test"]
    surv = fit_survival(X["train"][c_tr], tr[s.duration][c_tr], tr[s.event][c_tr],
                        X["test"][c_te], te[s.duration][c_te], te[s.event][c_te], seed=seed)

    log("  policy             off-policy evaluation on the held-out campaign")
    Xte = X["test"]
    rev_te = te[s.revenue].to_numpy()
    p_te = risk.predict(Xte)
    tau_te, sd_te = up.best.effect_with_sd(Xte)
    val_te = value_of_save(rev_te, surv.survival(Xte, econ.lifetime_cap_months), econ)
    prof_te = expected_profit(tau_te - econ.uncertainty_penalty * sd_te, p_te, val_te, rev_te, econ)
    reward = realized_reward(T["test"], Y["test"], val_te, rev_te, econ)
    mu0, mu1 = reward_model(p_te, tau_te, val_te, rev_te, econ)
    rng = np.random.default_rng(seed)
    rand_te = rng.random(len(p_te))
    curves = {"grid": np.linspace(0, 1, 51).tolist(),
              **{k: revenue_qini(v, T["test"], Y["test"], rev_te).tolist()
                 for k, v in {"uplift": prof_te, "risk": p_te, "random": rand_te}.items()}}
    dr_curves = budget_curves({"uplift": prof_te, "risk": p_te}, T["test"], reward, mu0, mu1)
    n_te = len(p_te)
    k_opt = int((prof_te > 0).sum())
    e = float(T["test"].mean())

    def value_at(score, k):
        target = np.zeros(n_te, int)
        target[np.argsort(-score)[:k]] = 1
        pv = lambda tg: policy_value(tg, T["test"], reward, e, mu0, mu1)
        return pv(target) - pv(np.zeros(n_te, int))

    v_up, v_risk = value_at(prof_te, k_opt), value_at(p_te, k_opt)
    v_all = value_at(np.ones(n_te), n_te)
    gap = bootstrap_gap(prof_te, p_te, k_opt, T["test"], reward, mu0, mu1, seed=seed)
    sel = lambda sc: np.isin(np.arange(n_te), np.argsort(-sc)[:k_opt])
    eff = {"retainiq": targeted_effect(sel(prof_te), T["test"], Y["test"], rev_te, seed=seed),
           "risk": targeted_effect(sel(p_te), T["test"], Y["test"], rev_te, seed=seed),
           "everyone": targeted_effect(np.ones(n_te, bool), T["test"], Y["test"], rev_te, seed=seed)}

    log("  scoring            current customers + reason codes")
    Xc = feat.transform(current)
    rev_c = current[s.revenue].to_numpy()
    p_c = risk.predict(Xc)
    tau_c, sd_c = up.best.effect_with_sd(Xc)
    S_c = surv.survival(Xc, econ.lifetime_cap_months)
    val_c = value_of_save(rev_c, S_c, econ)
    prof_c = expected_profit(tau_c - econ.uncertainty_penalty * sd_c, p_c, val_c, rev_c, econ)
    risk_cut = float(np.quantile(p_c, 0.75))
    seg = segment(p_c, tau_c, risk_cut)
    sv_risk = tree_shap(risk.explainer_model, Xc)
    why_risk = reason_codes(sv_risk, Xc, sign=1)
    imp = {"risk": global_importance(sv_risk, list(Xc.columns))}
    surrogate, fidelity = distill(up.best.effect, X["train"], seed)
    sv_up = tree_shap(surrogate, Xc)
    why_save = reason_codes(sv_up, Xc, sign=1)
    imp["uplift"] = global_importance(sv_up, list(Xc.columns))
    scored = current[[s.id]].copy() if s.id in current else pd.DataFrame(index=current.index)
    for c in ("plan", "contract", "region", s.revenue):
        if c in current:
            scored[c] = current[c].to_numpy()
    scored = scored.assign(
        churn_risk=p_c, uplift=tau_c, uplift_sd=sd_c, lifetime_months=S_c.sum(1), value_of_save=val_c,
        expected_profit=prof_c, segment=seg, recommend=np.where(prof_c > 0, "offer", "no offer"),
        risk_drivers=["; ".join(r) for r in why_risk], save_drivers=["; ".join(r) for r in why_save],
    ).sort_values("expected_profit", ascending=False).reset_index(drop=True)
    scored.insert(0, "rank", np.arange(1, len(scored) + 1))

    drift = pd.DataFrame([{"feature": c, "psi": psi(history[c], current[c])} for c in history.columns
                          if c not in s.reserved and c in current]).sort_values("psi", ascending=False)

    target = scored.recommend == "offer"
    summary = {
        "n_history": int(len(history)), "n_current": int(len(current)), "n_test": n_te,
        "ate": up.ate, "best_learner": up.best.name,
        "risk_auc": risk.metrics["auc"], "risk_auc_logit": risk.metrics["auc_logit"], "risk_pr_auc": risk.metrics["pr_auc"],
        "risk_ece": risk.metrics["ece"], "risk_brier": risk.metrics["brier"], "lift_top10": risk.metrics["lift_top10"],
        "c_index": surv.metrics["c_index"],
        "qini_best": float(up.scores.loc[up.scores.selected, "qini_test"].iloc[0]),
        "uplift_top20": float(up.scores.loc[up.scores.selected, "uplift_top20_test"].iloc[0]),
        "target_share_test": k_opt / n_te,
        "dr_profit_per_cust_retainiq": v_up, "dr_profit_per_cust_risk": v_risk, "dr_profit_per_cust_all": v_all,
        "dr_gap_mean": gap[0], "dr_gap_lo": gap[1], "dr_gap_hi": gap[2],
        "n_target": int(target.sum()), "target_revenue": float(scored.loc[target, s.revenue].sum()) if s.revenue in scored else 0.0,
        "expected_profit_targeted": float(scored.loc[target, "expected_profit"].sum()),
        "segments": scored.segment.value_counts().to_dict(),
        "sleeping_dogs_in_top_risk": int(((scored.segment == "Sleeping dog") & (scored.churn_risk >= risk_cut)).sum()),
        "risk_cut": risk_cut, "surrogate_r2": fidelity, "drift_max": float(drift.psi.max()) if len(drift) else 0.0,
    }
    summary["effects"] = eff
    summary["mrr_multiple"] = eff["retainiq"]["mrr_per_offer"] / eff["risk"]["mrr_per_offer"] if eff["risk"]["mrr_per_offer"] > 0 else None
    summary["dr_curves"] = dr_curves
    if truth is not None:
        summary["benchmark"] = oracle_benchmark(scored, truth, econ, s.id, s.revenue)
    return Result(scored, summary, risk, up, surv, curves, imp, drift, econ)
