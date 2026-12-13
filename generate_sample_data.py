"""Simulate a B2B SaaS customer base and a past randomized retention campaign.

Writes:
  sample_data/campaign_history.csv  customers from last year's campaign: features, treated flag,
                                    observed follow-up (days_observed, churn_event) and churned_90d
  sample_data/current_customers.csv today's customers to score (no outcomes)

Ground truth is deliberately heterogeneous. The offer (3 months at 20% off) helps some customers,
does nothing for others, and *backfires* on a few long-tenured annual customers (a reminder that the
renewal is coming). A model that only ranks by churn risk cannot see any of that.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "sample_data"
PLANS = {"Basic": (29, 0.42), "Pro": (79, 0.31), "Business": (199, 0.19), "Enterprise": (799, 0.08)}
sig = lambda z: 1 / (1 + np.exp(-z))


def customers(n: int, rng: np.random.Generator, start_id: int) -> pd.DataFrame:
    plan = rng.choice(list(PLANS), n, p=[v[1] for v in PLANS.values()])
    seats = np.clip(np.round(rng.lognormal(np.select([plan == "Enterprise", plan == "Business"], [2.9, 2.0], 1.0), 0.55)), 1, 250)
    base = np.array([PLANS[p][0] for p in plan])
    contract = np.where(rng.random(n) < np.where(np.isin(plan, ["Business", "Enterprise"]), 0.7, 0.3), "annual", "monthly")
    tenure = np.clip(np.round(rng.gamma(1.6, 11, n)), 1, 96)
    adopted = np.clip(np.round(rng.normal(3 + 0.04 * tenure + np.isin(plan, ["Business", "Enterprise"]) * 1.5, 1.6)), 0, 10)
    logins = rng.poisson(np.clip(4 + 1.6 * adopted + rng.normal(0, 3, n), 0.3, None))
    trend = np.round(rng.normal(0.02, 0.22, n) - 0.15 * (logins < 4) - 0.35 * (rng.random(n) < 0.08), 3)
    last_login = np.round(np.clip(rng.exponential(np.where(logins < 3, 30, 4)), 0, 120))
    tickets = rng.poisson(0.6 + 0.08 * seats ** 0.5 + 0.6 * (trend < -0.2))
    csat = np.where(rng.random(n) < 0.35, np.nan, np.clip(np.round(rng.normal(4.1 - 0.35 * (tickets > 2), 0.8)), 1, 5))
    payfail = rng.poisson(np.where(contract == "monthly", 0.25, 0.06))
    discount = np.where(rng.random(n) < 0.18, rng.choice([10, 15, 20, 25], n), 0)
    region = rng.choice(["North America", "Europe", "APAC", "LATAM"], n, p=[.46, .31, .15, .08])
    channel = rng.choice(["organic", "paid", "partner", "sales"], n, p=[.38, .27, .15, .20])
    mrr = np.round(base * np.where(plan == "Basic", 1, seats ** 0.42) * (1 - discount / 100), 2)
    return pd.DataFrame({
        "customer_id": [f"C{start_id + i:06d}" for i in range(n)], "plan": plan, "seats": seats.astype(int),
        "contract": contract, "tenure_months": tenure.astype(int), "mrr": mrr, "logins_30d": logins,
        "usage_trend_90d": trend, "days_since_login": last_login.astype(int), "features_adopted": adopted.astype(int),
        "support_tickets_90d": tickets, "csat": csat, "payment_failures_6m": payfail, "discount_pct": discount,
        "region": region, "channel": channel,
    })


def true_effects(d: pd.DataFrame, rng) -> tuple[np.ndarray, np.ndarray]:
    """Baseline churn logit (90-day) and treatment effect on that logit."""
    monthly = (d.contract == "monthly").to_numpy()
    trend, csat = d.usage_trend_90d, d.csat.fillna(3.6)
    z = (-2.55 + 0.75 * (d.tenure_months < 6) - 0.55 * (d.tenure_months > 36) + 0.85 * monthly
         - 0.85 * (d.features_adopted >= 5) - 0.04 * d.features_adopted
         + 1.25 * (trend < -0.15) + 0.75 * (trend < -0.35) - 0.55 * (trend > 0.15) - 0.6 * np.clip(trend, -0.8, 0.6)
         + 0.95 * (d.days_since_login > 14) + 0.008 * d.days_since_login
         + 0.55 * d.payment_failures_6m + 0.06 * d.support_tickets_90d
         + 0.85 * ((d.support_tickets_90d >= 3) & (csat < 4)) + 0.4 * (csat < 3) - 0.012 * d.discount_pct
         + 0.35 * (d.plan == "Basic") - 0.25 * (d.plan == "Enterprise")
         + 0.6 * monthly * (d.usage_trend_90d < -0.15) + 0.25 * (d.channel == "paid")
         + rng.normal(0, 0.35, len(d)))
    # persuadable: drifting (not collapsed) usage, still invested in the product, price-sensitive plan
    drift = sig(10 * (-trend - 0.08)) * sig(10 * (trend + 0.45))
    persuadable = drift * sig(1.5 * (d.features_adopted - 2.5)) * monthly * (1 - 0.6 * (d.plan == "Enterprise"))
    sleeping = (d.contract == "annual") * (d.tenure_months > 30) * (d.support_tickets_90d <= 1)
    # lost causes: already decided to leave, an offer will not change that
    lost = (d.payment_failures_6m >= 2) | (d.days_since_login > 30) | (trend < -0.45)
    z = z + 1.1 * lost                                   # customers on their way out are the riskiest of all
    tau = -1.8 * persuadable + 0.65 * sleeping - 0.15 * (~lost) * (1 - persuadable) * (1 - sleeping)
    return z.to_numpy(), np.where(lost, 0.0, tau).astype(float)


def main(n_hist: int = 60_000, n_now: int = 10_000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    hist = customers(n_hist, rng, 1)
    z, tau = true_effects(hist, rng)
    treated = (rng.random(n_hist) < 0.5).astype(int)
    p90 = sig(z + treated * tau)
    lam = -np.log1p(-p90) / 90                       # constant daily hazard reproducing the 90-day churn rate
    t_churn = rng.exponential(1 / lam)
    follow = rng.uniform(120, 365, n_hist)             # staggered follow-up = right censoring
    hist["treated"] = treated
    hist["days_observed"] = np.round(np.minimum(t_churn, follow)).astype(int).clip(1)
    hist["churn_event"] = (t_churn <= follow).astype(int)
    hist["churned_90d"] = (t_churn <= 90).astype(int)
    hist.to_csv(OUT / "campaign_history.csv", index=False)
    now = customers(n_now, rng, 500_001)
    now.to_csv(OUT / "current_customers.csv", index=False)
    zc, tc = true_effects(now, np.random.default_rng(seed + 1))
    truth = now[["customer_id"]].assign(true_churn_risk=sig(zc), true_uplift=sig(zc) - sig(zc + tc))
    truth.to_csv(OUT / "ground_truth_current.csv", index=False)
    print(f"{n_hist:,} campaign customers (churn {hist.churned_90d.mean():.1%}: control "
          f"{hist[hist.treated == 0].churned_90d.mean():.1%}, treated {hist[hist.treated == 1].churned_90d.mean():.1%}), "
          f"{n_now:,} current customers")


if __name__ == "__main__":
    main()
