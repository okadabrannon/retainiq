import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retainiq.data import Featurizer, Schema, psi, split
from retainiq.explain import reason_codes
from retainiq.policy import Economics, expected_profit, policy_value, segment, targeted_effect, value_of_save
from retainiq.survival import concordance, kaplan_meier, person_period
from retainiq.uplift import DRLearner, TLearner, qini

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data():
    if not (ROOT / "sample_data" / "campaign_history.csv").exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_sample_data.py")], check=True)
    h = pd.read_csv(ROOT / "sample_data" / "campaign_history.csv")
    return h.sample(12_000, random_state=1).reset_index(drop=True)


def toy_rct(n=8000, seed=0):
    """x1 decides who responds: effect = 0.25 when x1 > 0, else 0."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    t = rng.integers(0, 2, n)
    p0 = 1 / (1 + np.exp(-(-0.5 + 0.8 * X.x2)))
    tau = np.where(X.x1 > 0, 0.25, 0.0)
    y = (rng.random(n) < np.clip(p0 - t * tau, 0, 1)).astype(int)
    return X, t, y, tau


def test_qini_perfect_beats_random():
    X, t, y, tau = toy_rct()
    good, rand = qini(tau + 1e-6 * X.x2.to_numpy(), t, y), qini(np.random.default_rng(1).random(len(t)), t, y)
    assert good["coef"] > 0.01 > abs(rand["coef"])
    assert abs(good["ate"] - tau.mean()) < 0.03


@pytest.mark.parametrize("Learner", [TLearner, DRLearner])
def test_learners_recover_heterogeneity(Learner):
    X, t, y, tau = toy_rct()
    est = Learner().fit(X, t, y).effect(X)
    assert est[tau > 0].mean() - est[tau == 0].mean() > 0.15


def test_policy_value_matches_truth_on_rct():
    X, t, y, tau = toy_rct(20_000)
    reward = 1 - y
    treat_responders = (X.x1 > 0).astype(int).to_numpy()
    none = policy_value(np.zeros(len(t), int), t, reward, 0.5)
    v = policy_value(treat_responders, t, reward, 0.5)
    assert abs((v - none) - tau.mean()) < 0.02


def test_targeted_effect_and_segments():
    X, t, y, tau = toy_rct(20_000)
    sel = (X.x1 > 0).to_numpy()
    e = targeted_effect(sel, t, y, np.full(len(t), 100.0), reps=50)
    assert abs(e["churn_cut"] - 0.25) < 0.04 and e["mrr_lo"] < e["mrr_per_offer"] < e["mrr_hi"]
    seg = segment(np.array([0.5, 0.1, 0.6, 0.1]), np.array([0.1, -0.05, 0.0, 0.0]), risk_cut=0.4)
    assert seg.tolist() == ["Persuadable", "Sleeping dog", "Lost cause", "Sure thing"]


def test_economics():
    econ = Economics()
    S = np.ones((2, 36))
    v = value_of_save(np.array([100.0, 100.0]), S, econ)
    assert np.allclose(v, 100 * econ.margin * econ.lifetime_cap_months)
    p = expected_profit(np.array([0.0, 0.3]), np.array([0.2, 0.4]), v, np.array([100.0, 100.0]), econ)
    assert p[0] < 0 < p[1]  # no effect = pure cost; a real effect pays for the discount


def test_survival_pieces():
    d, e = np.array([5, 10, 15, 20]), np.array([1, 1, 0, 1])
    km = kaplan_meier(d, e, [4, 5, 10, 20])
    assert np.allclose(km, [1, 0.75, 0.5, 0.0])
    assert concordance(d, e, -d) == 1.0
    Xp, y = person_period(pd.DataFrame({"a": [1, 2]}), [65, 20], [1, 0], horizon=12)
    assert len(Xp) == 4 and y.tolist() == [0, 0, 1, 0]


def test_featurizer_split_and_drift(data):
    s = Schema()
    f = Featurizer(s).fit(data)
    X = f.transform(data.head(50).drop(columns=["plan"]))  # missing column at scoring time still aligns
    assert list(X.columns) == f.columns_ and "plan=Basic" in f.columns_ and s.treatment not in f.columns_
    parts = split(data, s)
    assert sum(len(v) for v in parts.values()) == len(data)
    assert psi(data.tenure_months, data.tenure_months) < 1e-6 and psi(data.tenure_months, data.tenure_months + 40) > 0.5


def test_reason_codes_dedupe():
    X = pd.DataFrame({"contract=monthly": [1.0], "contract=annual": [0.0], "usage_trend_90d": [-0.3]})
    codes = reason_codes(np.array([[0.5, 0.4, 0.3]]), X)
    assert codes[0] == ["contract: monthly", "usage trend (90d) -30%"]


def test_end_to_end(data, tmp_path):
    from retainiq.engine import run
    from retainiq.report import render_html, write_excel
    hist, cur = data.iloc[:9000], data.iloc[9000:].drop(columns=["treated", "days_observed", "churn_event", "churned_90d"])
    res = run(hist, cur, log=lambda *_: None)
    s = res.summary
    assert s["risk_auc"] > 0.75 and s["risk_ece"] < 0.05 and s["c_index"] > 0.7
    assert s["uplift_top20"] > s["ate"]
    assert res.scored.expected_profit.is_monotonic_decreasing and len(res.scored) == len(cur)
    assert "__DATA__" not in render_html(res, tmp_path / "r.html").read_text()
    assert write_excel(res, tmp_path / "r.xlsx").stat().st_size > 20_000
