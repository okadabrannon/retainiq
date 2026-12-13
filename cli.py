"""Command line: retainiq CAMPAIGN.csv [--score CURRENT.csv] [--out reports]"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

from .data import Schema
from .engine import run
from .policy import Economics
from .report import render_html, write_excel

C = {"p": "\033[95m", "c": "\033[96m", "g": "\033[92m", "y": "\033[93m", "r": "\033[91m", "d": "\033[2m", "x": "\033[0m"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="retainiq", description="Uplift-based retention targeting from a past randomized campaign.")
    ap.add_argument("history", help="past campaign CSV: features + treatment flag + outcome + follow-up")
    ap.add_argument("--score", help="current customers to score (defaults to the history file)")
    ap.add_argument("--truth", help="simulation only: ground-truth file for the oracle benchmark")
    ap.add_argument("--id", default="customer_id"); ap.add_argument("--treatment", default="treated")
    ap.add_argument("--outcome", default="churned_90d"); ap.add_argument("--duration", default="days_observed")
    ap.add_argument("--event", default="churn_event"); ap.add_argument("--revenue", default="mrr")
    ap.add_argument("--discount", type=float, default=0.20, help="offer discount (default 0.20)")
    ap.add_argument("--months", type=int, default=3, help="offer length in months (default 3)")
    ap.add_argument("--contact-cost", type=float, default=8.0)
    ap.add_argument("--margin", type=float, default=0.80)
    ap.add_argument("--company", default="Northbeam Software")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    t0 = time.time()
    schema = Schema(a.id, a.treatment, a.outcome, a.duration, a.event, a.revenue)
    econ = Economics(margin=a.margin, offer_months=a.months, offer_discount=a.discount, contact_cost=a.contact_cost)
    hist = pd.read_csv(a.history)
    cur = pd.read_csv(a.score) if a.score else None
    truth = pd.read_csv(a.truth) if a.truth else None
    print(f"\n{C['p']}retainiq{C['x']} {C['d']}· retention uplift engine{C['x']}\n")
    res = run(hist, cur, schema, econ, truth=truth, log=lambda m: print(f"{C['d']}{m}{C['x']}"))
    out = Path(a.out)
    html = render_html(res, out / "retention_report.html", company=a.company)
    xlsx = write_excel(res, out / "retention_actions.xlsx")
    res.scored.to_csv(out / "action_list.csv", index=False)
    s, e = res.summary, res.summary["effects"]
    print(f"\n  Churn model        AUC {s['risk_auc']:.3f}  {C['d']}(logistic {s['risk_auc_logit']:.3f}) · ECE {s['risk_ece']:.4f} · C-index {s['c_index']:.3f}{C['x']}")
    print(f"  Uplift             top-20% churn cut {C['c']}{s['uplift_top20']:.1%}{C['x']} vs {s['ate']:.1%} average")
    print(f"  Held-out picks     retainiq {C['g']}{e['retainiq']['churn_cut']:.1%}{C['x']} · churn-risk {e['risk']['churn_cut']:.1%} · everyone {e['everyone']['churn_cut']:.1%}")
    if "benchmark" in s:
        b = s["benchmark"]["capture"]
        print(f"  Oracle benchmark   retainiq {C['g']}{b['retainiq']:.0%}{C['x']} of max profit · churn-risk {b['churn risk']:.0%} · everyone {C['r']}{b['everyone']:.0%}{C['x']}")
    print(f"  Recommendation     contact {C['p']}{s['n_target']:,}{C['x']} of {s['n_current']:,} · projected profit {C['g']}${s['expected_profit_targeted']:,.0f}{C['x']}")
    print(f"\n  {C['d']}report{C['x']} {html}\n  {C['d']}excel {C['x']} {xlsx}\n  {C['d']}csv   {C['x']} {out / 'action_list.csv'}\n  {C['d']}done in {time.time() - t0:.0f}s{C['x']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
