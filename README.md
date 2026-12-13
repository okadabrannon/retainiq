<div align="center">

# ◎ retainiq

**Stop paying customers who were never going to leave.**
Churn models tell you *who might leave*. retainiq tells you *who an offer will actually keep*, what each save is worth, and exactly where to stop spending, all validated on your own randomized campaign data.

![Python](https://img.shields.io/badge/python-3.10%2B-f472b6?style=flat-square)
![Causal ML](https://img.shields.io/badge/causal%20ML-S%2FT%2FX%2FDR%20learners-818cf8?style=flat-square)
![Survival](https://img.shields.io/badge/survival-discrete--time%20hazard-22d3ee?style=flat-square)
![Explainable](https://img.shields.io/badge/explainable-TreeSHAP-a3e635?style=flat-square)
[![CI](https://github.com/okadabrannon/retainiq/actions/workflows/ci.yml/badge.svg)](https://github.com/okadabrannon/retainiq/actions/workflows/ci.yml)

### [▶ Open the live report and drag the budget slider](https://okadabrannon.github.io/retainiq/)

<a href="https://okadabrannon.github.io/retainiq/"><img src="docs/preview.svg" alt="retainiq report" width="960"></a>

</div>

---

## The problem with churn scores

The standard playbook: score every customer for churn risk, send a discount to the riskiest. It quietly loses money in four ways:

| Segment | What a churn model sees | What actually happens when you send the offer |
|---|---|---|
| **Persuadables** | medium-high risk | the offer changes their mind: **the only customers worth paying** |
| **Sure things** | low risk | they stay anyway; you just gave away margin |
| **Lost causes** | highest risk | they leave anyway; the offer is wasted |
| **Sleeping dogs** | low risk | the contact *reminds* them to cancel: the offer **causes** churn |

A risk score ranks lost causes first and can't see sleeping dogs at all. The quantity that matters is the **causal effect of the offer on each customer**, which needs uplift modeling, plus a value for each save, which needs survival analysis.

## What retainiq does

```
past randomized campaign ─┬─► churn risk     calibrated gradient boosting (control arm)
(features, offer yes/no,  ├─► uplift         S / T / X / DR meta-learners → calibrated → ensembled
 outcome, follow-up)      ├─► lifetime       discrete-time hazard model → expected remaining months
                          └─► validation     held-out RCT effects · doubly-robust off-policy value
today's customers ────────► expected profit per customer → ranked action list with reason codes
```

| Stage | Method |
|---|---|
| **Churn risk** | Histogram gradient boosting trained on the **control arm only** (risk *if we do nothing*), isotonic calibration with 5-fold CV, benchmarked against regularized logistic regression. ROC-AUC, PR-AUC, Brier, ECE, lift. |
| **Uplift** | Four meta-learners: **S-learner**, **T-learner**, **X-learner** (Künzel et al. 2019) and a cross-fitted **DR-learner** (Kennedy 2020). Each is **linearly calibrated** against doubly-robust pseudo-outcomes on a validation split (slope < 1 shrinks over-confident learners), then **ensembled**. |
| **Uncertainty** | The spread between the four learners measures how thin the evidence is for each customer. Targeting ranks on *uplift − 1 × disagreement*, so the budget doesn't go to large accounts where the effect is a guess. |
| **Lifetime value** | **Discrete-time hazard model**: person-period expansion over 12 monthly intervals with exact right-censoring, gradient-boosted hazards, survival extrapolated with the terminal hazard. Harrell's C on held-out data. |
| **Decision** | Expected profit = uplift × margin × MRR × expected lifetime − discount paid by *everyone who stays* − contact cost. Contact everyone with positive expected profit. |
| **Validation** | On a held-out third of the randomized campaign: churn reduction *inside* each targeted group (retainiq vs churn-risk vs everyone, same budget), retained MRR per offer with bootstrap intervals, and a **doubly-robust off-policy estimate** (Dudík et al. 2011) of the profit difference. |
| **Explainability** | Exact **TreeSHAP** reason codes for churn risk; uplift reasons come from a distilled surrogate of the ensemble with its fidelity (R²) reported. |
| **Monitoring** | Population stability index for every feature, campaign vs today. |

## Results on the sample data

A simulated B2B SaaS company: 60,000 customers in last year's randomized retention campaign (20% off for 3 months), 10,000 customers to score today. Ground truth is known, so the method can be benchmarked against the best possible targeting.

```
retainiq · retention uplift engine

  Churn model        AUC 0.845  (logistic 0.827) · ECE 0.0142 · C-index 0.796
  Uplift             top-20% churn cut 15.3% vs 5.1% average
  Held-out picks     retainiq 14.9% · churn-risk 11.3% · everyone 5.1%
  Oracle benchmark   retainiq 67% of max profit · churn-risk 10% · everyone -538%
  Recommendation     contact 1,732 of 10,000 · projected profit $173,526
```

- **Ground-truth benchmark:** at the same budget, retainiq captures **67%** of the maximum achievable profit. Churn-risk targeting captures **10%**. Sending the offer to everyone *loses* more than five times the achievable profit, because the discount goes to thousands of customers who would have stayed.
- **Randomized evidence:** among the customers retainiq picks, the offer cuts churn by **14.9 points** (±1.7), vs 11.3 for churn-risk picks and 5.1 if everyone gets it.
- **Sleeping dogs:** 143 customers for whom the offer is predicted to *increase* churn are left alone.
- **Honesty note:** ranking by uplift alone captures 77% in the benchmark. retainiq trades a little of that for a rule that also sets the budget and refuses to bet on thin evidence. Dollar-weighted off-policy estimates are reported with their (wide) confidence interval rather than oversold.

## Quick start

```bash
pip install git+https://github.com/okadabrannon/retainiq
python scripts/generate_sample_data.py
retainiq sample_data/campaign_history.csv --score sample_data/current_customers.csv \
         --truth sample_data/ground_truth_current.csv
```

Outputs `reports/retention_report.html` (interactive), `reports/retention_actions.xlsx` and `reports/action_list.csv`.

### Your data

One row per customer from a past campaign where the offer was **randomly** assigned (even a 50/50 holdout on a single send is enough):

| Column | Meaning | Flag |
|---|---|---|
| `customer_id` | identifier | `--id` |
| `treated` | 1 = got the offer, 0 = holdout | `--treatment` |
| `churned_90d` | churned within the window | `--outcome` |
| `days_observed`, `churn_event` | follow-up length and whether churn was observed (for survival) | `--duration`, `--event` |
| `mrr` | monthly revenue | `--revenue` |
| *anything else* | features: usage, tenure, plan, tickets, payments… | automatic |

Offer economics are flags: `--discount 0.2 --months 3 --contact-cost 8 --margin 0.8`.

```python
import pandas as pd
from retainiq import run
res = run(pd.read_csv("campaign.csv"), pd.read_csv("customers_today.csv"))
res.scored.head()          # ranked action list with uplift, value, expected profit, reason codes
res.summary["effects"]     # held-out randomized validation
```

## Project layout

```
src/retainiq/
  data.py        schema, featurizer (frozen one-hot, NaN-native), stratified splits, PSI drift
  risk.py        calibrated churn model, ECE / reliability, logistic benchmark
  uplift.py      S/T/X/DR meta-learners, DR calibration, ensemble, Qini
  survival.py    person-period hazard model, Kaplan-Meier, Harrell's C
  policy.py      value of a save, expected profit, segments, doubly-robust off-policy evaluation
  explain.py     TreeSHAP reason codes, surrogate distillation
  engine.py      end-to-end fit, validation and scoring
  report.py      interactive HTML report and Excel workbook
tests/           10 tests: learners recover planted effects, unbiased policy value on a toy RCT,
                 KM / C-index / person-period correctness, reason codes, end-to-end
```

## References

Künzel, Sekhon, Bickel & Yu (2019), *Metalearners for estimating heterogeneous treatment effects*, PNAS ·
Kennedy (2020), *Towards optimal doubly robust estimation of heterogeneous causal effects* ·
Dudík, Langford & Li (2011), *Doubly robust policy evaluation and learning*, ICML ·
Radcliffe (2007), *Using control groups to target on predicted lift* (Qini) ·
Lundberg et al. (2020), *From local explanations to global understanding with explainable AI for trees*, Nature MI

---

<div align="center">

Built by **Brannon Okada** · [Blue Peak Intelligence](https://github.com/okadabrannon)
Want this run on your customer base? I deliver it as a service. Reach out on Upwork.

</div>
