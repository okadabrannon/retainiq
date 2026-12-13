"""Dark interactive report (budget slider, persuadables map, Qini, calibration, survival) and Excel export."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Result
from .survival import PERIOD


def _r(x, d=4):
    return [round(float(v), d) for v in x]


def _payload(res: Result, company: str) -> dict:
    s, sc = res.summary, res.scored
    rng = np.random.default_rng(3)
    sample = sc.iloc[rng.choice(len(sc), min(1800, len(sc)), replace=False)]
    ranked = sc.sort_values("expected_profit", ascending=False)
    by_risk = sc.sort_values("churn_risk", ascending=False)
    grid = np.linspace(0, 0.6, 61)
    cum = lambda d: [float(d.expected_profit.iloc[: int(round(g * len(d)))].sum()) for g in grid]
    saves = lambda d: [float((d.uplift.iloc[: int(round(g * len(d)))]).sum()) for g in grid]
    learners = {k: _r(v["curve"]) for k, v in res.uplift.curves.items()}
    rev_col = res_rev = "mrr" if "mrr" in sc else None
    top = sc.head(250)
    sm = res.survival.metrics
    return {
        "company": company, "generated": datetime.now().strftime("%b %d, %Y"),
        "summary": {k: v for k, v in s.items() if k not in ("dr_curves",)},
        "risk_metrics": res.risk.metrics, "reliability": res.risk.reliability,
        "learners": json.loads(res.uplift.scores.round(5).to_json(orient="records")),
        "qini_grid": _r(np.linspace(0, 1, len(next(iter(res.uplift.curves.values()))["curve"]))), "qini": learners,
        "qini_random": _r(next(iter(res.uplift.curves.values()))["random"]),
        "rev_qini": {k: _r(v, 3) for k, v in res.curves.items() if k != "grid"}, "rev_grid": _r(res.curves["grid"]),
        "budget": {"grid": _r(grid), "retainiq": cum(ranked), "risk": cum(by_risk),
                   "saves": saves(ranked), "saves_risk": saves(by_risk),
                   "revenue": [float(ranked[rev_col].iloc[: int(round(g * len(ranked)))].sum()) if rev_col else 0 for g in grid]},
        "scatter": [[round(float(a), 4), round(float(b), 4), c, round(float(m), 0)] for a, b, c, m in
                    zip(sample.churn_risk, sample.uplift, sample.segment, sample.get(rev_col, pd.Series(np.zeros(len(sample)))))],
        "survival": {"months": list(range(1, len(sm["km"]) + 1)), "km": _r(sm["km"]), "pred": _r(sm["predicted_curve"]),
                     "terciles": {k: _r(v) for k, v in sm["km_by_tercile"].items()}, "c_index": sm["c_index"]},
        "importance": {k: [{"label": d["label"], "v": round(d["importance"], 5)} for d in v[:10]] for k, v in res.importance.items()},
        "drift": json.loads(res.drift.head(8).round(4).to_json(orient="records")),
        "top": json.loads(top.drop(columns=["recommend"]).round(4).to_json(orient="records")),
        "economics": res.economics.__dict__,
    }


def render_html(res: Result, path, company: str = "Northbeam Software") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.replace("__DATA__", json.dumps(_payload(res, company), default=str)), encoding="utf-8")
    return path


def write_excel(res: Result, path) -> Path:
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    s = res.summary
    flat = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
    eff = pd.DataFrame(s["effects"]).T.reset_index(names="targeting")
    sheets = {
        "Action List": res.scored, "Summary": pd.DataFrame(list(flat.items()), columns=["metric", "value"]),
        "Validation": eff, "Uplift Learners": res.uplift.scores,
        "Risk Calibration": pd.DataFrame(res.risk.reliability), "Drift (PSI)": res.drift,
    }
    if "benchmark" in s:
        b = s["benchmark"]
        sheets["Benchmark"] = pd.DataFrame({"rule": list(b["capture"]), "true_profit": list(b["profit"].values()),
                                            "share_of_oracle": list(b["capture"].values())})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF")
                c.fill = PatternFill("solid", fgColor="2E1065")
            for i, col in enumerate(df.columns, 1):
                w = max(len(str(col)), *(len(str(x)) for x in df[col].head(200))) if len(df) else len(str(col))
                ws.column_dimensions[get_column_letter(i)].width = min(60, w + 2)
            ws.freeze_panes = "A2"
    return path


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>retainiq · Retention Uplift Engine</title><style>
:root{--bg:#07050f;--p:rgba(255,255,255,.04);--l:rgba(255,255,255,.09);--t:#eef0fb;--m:#9aa0c3;--f:#61668c;
--em:#34d399;--co:#fb7185;--am:#fbbf24;--vi:#a78bfa;--cy:#22d3ee;--pk:#f472b6;--in:#818cf8;--lime:#a3e635}
*{box-sizing:border-box;margin:0;padding:0}html{background:var(--bg)}
body{font:14px/1.5 "Segoe UI",Inter,system-ui,sans-serif;color:var(--t);min-height:100vh;overflow-x:hidden}
.aurora{position:fixed;inset:-20%;z-index:-1;filter:blur(80px);opacity:.8;pointer-events:none}
.aurora i{position:absolute;border-radius:50%;mix-blend-mode:screen;animation:drift 28s ease-in-out infinite alternate}
.aurora i:nth-child(1){width:46vw;height:46vw;left:56%;top:-8%;background:radial-gradient(circle,rgba(244,114,182,.28),transparent 65%)}
.aurora i:nth-child(2){width:46vw;height:46vw;left:-6%;top:8%;background:radial-gradient(circle,rgba(129,140,248,.34),transparent 65%);animation-duration:34s}
.aurora i:nth-child(3){width:40vw;height:40vw;left:30%;top:55%;background:radial-gradient(circle,rgba(34,211,238,.22),transparent 65%);animation-duration:39s}
.aurora i:nth-child(4){width:28vw;height:28vw;left:75%;top:60%;background:radial-gradient(circle,rgba(163,230,53,.14),transparent 65%);animation-duration:30s}
@keyframes drift{to{transform:translate(4vw,3vh) scale(1.12)}}
.grid{position:fixed;inset:0;z-index:-1;background:linear-gradient(90deg,rgba(255,255,255,.02) 1px,transparent 1px) 0 0/40px 100%,linear-gradient(rgba(255,255,255,.02) 1px,transparent 1px) 0 0/100% 40px;mask:linear-gradient(#000,transparent 80%)}
.w{max-width:1380px;margin:0 auto;padding:34px 28px 56px}.num{font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:16px;margin-bottom:24px}
.brand{display:flex;gap:14px;align-items:center}.logo{width:50px;height:50px;border-radius:16px;display:grid;place-items:center;
background:conic-gradient(from 140deg,rgba(244,114,182,.38),rgba(129,140,248,.4),rgba(34,211,238,.35),rgba(163,230,53,.28),rgba(244,114,182,.38));border:1px solid var(--l);box-shadow:0 0 36px -6px rgba(244,114,182,.6)}
.ey{font-size:11px;letter-spacing:.22em;text-transform:uppercase;font-weight:700;background:linear-gradient(90deg,var(--pk),var(--in),var(--cy));-webkit-background-clip:text;background-clip:text;color:transparent}
h1{font-size:29px;letter-spacing:-.02em}.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12px;color:var(--m);padding:6px 12px;border-radius:99px;background:var(--p);border:1px solid var(--l)}.chip b{color:var(--t)}
.card{background:linear-gradient(180deg,rgba(255,255,255,.055),rgba(255,255,255,.022));border:1px solid var(--l);border-radius:20px;padding:20px;position:relative;overflow:hidden;backdrop-filter:blur(14px)}
.card h2{font-size:13px;color:var(--m);font-weight:600;margin-bottom:14px;display:flex;justify-content:space-between;gap:10px;align-items:baseline;flex-wrap:wrap}
.sub{color:var(--f);font-weight:400;font-size:12px}.g{display:grid;gap:16px;margin-bottom:16px}
.k{grid-template-columns:repeat(6,1fr)}.c2{grid-template-columns:1fr 1fr}.c21{grid-template-columns:1.45fr 1fr}.c3{grid-template-columns:1fr 1fr 1fr}
.tile{padding:18px}.tile::before{content:"";position:absolute;inset:0 0 auto 0;height:3px;background:var(--a);box-shadow:0 0 18px var(--a)}
.tile::after{content:"";position:absolute;right:-40px;top:-40px;width:120px;height:120px;border-radius:50%;background:radial-gradient(circle,var(--a),transparent 70%);opacity:.16}
.lb{font-size:11px;color:var(--m);text-transform:uppercase;letter-spacing:.08em}.v{font-size:27px;font-weight:750;margin-top:6px;letter-spacing:-.02em}.s{font-size:12px;color:var(--f)}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--m);font-size:11px;text-transform:uppercase;letter-spacing:.07em;padding:9px 10px;border-bottom:1px solid var(--l);font-weight:600;white-space:nowrap}
td{padding:9px 10px;border-bottom:1px solid rgba(255,255,255,.045);vertical-align:top}.r{text-align:right}tr:hover td{background:rgba(255,255,255,.02)}
.pill{font-size:11px;padding:2px 9px;border-radius:99px;border:1px solid;display:inline-block;white-space:nowrap}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:9px;background:linear-gradient(90deg,var(--pk),var(--in) var(--pct,0%),rgba(255,255,255,.08) var(--pct,0%));outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;box-shadow:0 0 0 4px var(--in),0 0 20px var(--pk);cursor:pointer}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:#fff;border:3px solid var(--in)}
.seg{display:inline-flex;border:1px solid var(--l);border-radius:11px;overflow:hidden}.seg button{background:transparent;border:0;color:var(--m);padding:6px 12px;font:inherit;font-size:12px;cursor:pointer}
.seg button.on{background:linear-gradient(90deg,rgba(244,114,182,.25),rgba(129,140,248,.25));color:var(--t)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.st{background:rgba(0,0,0,.25);border:1px solid var(--l);border-radius:14px;padding:11px 13px}.st b{display:block;font-size:20px;margin-top:2px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--m);margin-top:8px}.legend i{display:inline-block;width:12px;height:12px;border-radius:4px;margin-right:6px;vertical-align:-1px}
.q{width:100%;background:rgba(0,0,0,.3);border:1px solid var(--l);border-radius:10px;padding:9px 12px;color:var(--t);font:inherit;margin-bottom:10px;outline:none}
.q:focus{border-color:rgba(129,140,248,.6);box-shadow:0 0 0 4px rgba(129,140,248,.12)}
.why{font-size:12px;color:var(--m);line-height:1.45}.why b{color:var(--t);font-weight:600}
.bar{height:8px;border-radius:9px;background:rgba(255,255,255,.07);overflow:hidden}.bar i{display:block;height:100%;border-radius:9px}
.tip{position:fixed;pointer-events:none;background:rgba(14,10,30,.94);border:1px solid var(--l);border-radius:12px;padding:9px 12px;font-size:12px;opacity:0;transition:opacity .1s;z-index:9;min-width:150px}
.method{font-size:12.5px;color:var(--m);line-height:1.7}.method b{color:var(--t)}
footer{margin-top:24px;color:var(--f);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.fade{opacity:0;transform:translateY(10px);animation:in .7s cubic-bezier(.2,.7,.2,1) forwards}@keyframes in{to{opacity:1;transform:none}}
svg text{font-family:inherit}.scroll{max-height:560px;overflow:auto}
@media(max-width:1150px){.k{grid-template-columns:repeat(3,1fr)}.c2,.c21,.c3{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
</style></head><body><div class="aurora"><i></i><i></i><i></i><i></i></div><div class="grid"></div><div class="w">
<header class="fade"><div class="brand"><div class="logo"><svg width="30" height="30" viewBox="0 0 30 30"><defs><linearGradient id="lg" x1="0" y1="1" x2="1" y2="0"><stop stop-color="#f472b6"/><stop offset=".5" stop-color="#818cf8"/><stop offset="1" stop-color="#22d3ee"/></linearGradient></defs>
<circle cx="15" cy="15" r="10" fill="none" stroke="url(#lg)" stroke-width="3" stroke-dasharray="48 15" stroke-linecap="round"/><path d="M15 9 L15 17 M11 13 L15 9 L19 13" stroke="#a3e635" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
<div><div class="ey" id="co"></div><h1>Retention Uplift Engine</h1></div></div><div class="chips" id="meta"></div></header>
<section class="g k" id="kpis"></section>
<section class="g c21"><div class="card fade"><h2><span>Campaign budget: who to contact</span><span class="seg" id="mode"><button data-m="retainiq" class="on">retainiq ranking</button><button data-m="risk">churn-risk ranking</button></span></h2>
<div id="budget"></div><div style="margin-top:6px"><input type="range" id="share" min="0" max="60" step="1" value="0"></div>
<div class="stats"><div class="st"><span class="lb">Customers contacted</span><b class="num" id="b_n"></b></div><div class="st"><span class="lb">Projected profit</span><b class="num" id="b_p"></b></div>
<div class="st"><span class="lb">Expected saves</span><b class="num" id="b_s"></b></div><div class="st"><span class="lb">MRR covered</span><b class="num" id="b_r"></b></div></div>
<div class="legend"><span><i style="background:linear-gradient(90deg,#f472b6,#818cf8)"></i>retainiq: rank by conservative expected profit</span><span><i style="background:#61668c"></i>churn-risk ranking</span><span><i style="background:#a3e635"></i>profit-optimal stop</span></div></div>
<div class="card fade"><h2><span>Who the offer actually moves</span><span class="sub">each dot = a customer · size = MRR</span></h2><div id="quad"></div>
<div class="legend" id="segleg"></div></div></section>
<section class="g c2"><div class="card fade"><h2><span>Validated on the held-out campaign</span><span class="sub">randomized: what the offer really did inside each group</span></h2><div id="valid"></div></div>
<div class="card fade"><h2><span id="bm_t">Ground-truth benchmark</span><span class="sub" id="bm_s"></span></h2><div id="bench"></div></div></section>
<section class="g c2"><div class="card fade"><h2><span>Qini curves · uplift learners</span><span class="sub">incremental customers retained vs share targeted (test set)</span></h2><div id="qini"></div><div class="legend" id="qleg"></div></div>
<div class="card fade"><h2><span>Uplift model tournament</span><span class="sub">calibrated on validation DR pseudo-outcomes</span></h2><table><thead><tr><th>Learner</th><th class="r">Qini (val)</th><th class="r">Qini (test)</th><th class="r">Top-20% uplift</th><th class="r">Calib. slope</th></tr></thead><tbody id="learn"></tbody></table><p class="method" style="margin-top:12px" id="learn_note"></p></div></section>
<section class="g c3"><div class="card fade"><h2><span>Churn-risk calibration</span><span class="sub" id="cal_s"></span></h2><div id="cal"></div><table style="margin-top:8px" id="riskm"></table></div>
<div class="card fade"><h2><span>Survival by predicted risk</span><span class="sub" id="surv_s"></span></h2><div id="surv"></div><div class="legend"><span><i style="background:#34d399"></i>low</span><span><i style="background:#fbbf24"></i>mid</span><span><i style="background:#fb7185"></i>high</span><span style="color:#9aa0c3">dashed = model average</span></div></div>
<div class="card fade"><h2><span>What drives churn vs what makes a customer saveable</span><span class="sub">mean |SHAP|</span></h2><div id="imp"></div></div></section>
<section class="g"><div class="card fade"><h2><span>Action list</span><span class="sub">top customers by conservative expected profit · reason codes from TreeSHAP</span></h2><input class="q" id="q" placeholder="Search customer, plan, segment, reason…"><div class="scroll"><table><thead><tr><th>#</th><th>Customer</th><th>Plan</th><th class="r">MRR</th><th class="r">Churn risk</th><th class="r">Uplift</th><th>Segment</th><th class="r">Exp. profit</th><th>Why at risk</th><th>Why saveable</th></tr></thead><tbody id="act"></tbody></table></div></div></section>
<section class="g c2"><div class="card fade"><h2><span>How it works</span></h2><p class="method" id="method"></p></div>
<div class="card fade"><h2><span>Data drift · campaign vs today</span><span class="sub">population stability index</span></h2><table><thead><tr><th>Feature</th><th class="r">PSI</th><th>Status</th></tr></thead><tbody id="drift"></tbody></table></div></section>
<footer><span>Generated by <b>retainiq</b> · Blue Peak Intelligence</span><span id="gen"></span></footer></div><div class="tip" id="tip"></div>
<script>
const D=__DATA__,S=D.summary,$=i=>document.getElementById(i);
const usd=v=>(v<0?'−':'')+'$'+Math.abs(v).toLocaleString(undefined,{maximumFractionDigits:0});
const k$=v=>{const a=Math.abs(v);return (v<0?'−':'')+'$'+(a>=1e6?(a/1e6).toFixed(2)+'M':a>=1e4?Math.round(a/1e3)+'k':a>=1e3?(a/1e3).toFixed(1)+'k':Math.round(a))};
const pct=(v,d=0)=>(v*100).toFixed(d)+'%',pp=(v,d=1)=>(v*100).toFixed(d)+' pts',esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const SEG={Persuadable:'#a3e635','Sure thing':'#22d3ee','Lost cause':'#fb7185','Sleeping dog':'#fbbf24'};
const tip=$('tip');const showTip=(e,h)=>{tip.innerHTML=h;tip.style.opacity=1;tip.style.left=Math.min(innerWidth-220,e.clientX+14)+'px';tip.style.top=(e.clientY-8)+'px'},hideTip=()=>tip.style.opacity=0;
$('co').textContent=D.company;$('gen').textContent='Generated '+D.generated;
$('meta').innerHTML=`<span class="chip"><b>${S.n_history.toLocaleString()}</b> campaign customers</span><span class="chip"><b>${S.n_current.toLocaleString()}</b> scored today</span><span class="chip">ATE <b>${pp(S.ate)}</b></span><span class="chip">${esc(S.best_learner)}</span>`;
const E=S.effects,B=S.benchmark;
const tiles=[
 ['Customers to contact',S.n_target.toLocaleString(),pct(S.n_target/S.n_current,1)+' of base · profit-optimal','var(--pk)'],
 ['Projected profit',k$(S.expected_profit_targeted),'conservative, this campaign','var(--lime)'],
 ['Offer response in picks',pp(E.retainiq.churn_cut),'vs '+pp(E.everyone.churn_cut)+' if sent to everyone','var(--cy)'],
 B?['Profit captured',pct(B.capture.retainiq),'of oracle · churn-risk gets '+pct(B.capture['churn risk']),'var(--in)']:['Top-20% uplift',pp(S.uplift_top20),'vs '+pp(S.ate)+' average','var(--in)'],
 ['Churn model AUC',S.risk_auc.toFixed(3),'ECE '+S.risk_ece.toFixed(3)+' · logistic '+S.risk_auc_logit.toFixed(3),'var(--vi)'],
 ['Sleeping dogs spared',(S.segments['Sleeping dog']||0).toLocaleString(),'customers an offer would push out','var(--am)']];
$('kpis').innerHTML=tiles.map((t,i)=>`<div class="card tile fade" style="--a:${t[3]};animation-delay:${i*60}ms"><div class="lb">${t[0]}</div><div class="v num">${t[1]}</div><div class="s">${t[2]}</div></div>`).join('');

/* ---------- budget ---------- */
let mode='retainiq';const G=D.budget.grid,optI=Math.round(S.n_target/S.n_current*100);
function budget(){const W=820,H=330,PL=64,PR=14,PT=14,PB=34,cur=D.budget[mode],alt=D.budget[mode==='retainiq'?'risk':'retainiq'];
 const all=[...D.budget.retainiq,...D.budget.risk,0],lo=Math.min(...all),hi=Math.max(...all),pad=(hi-lo)*.08,y0=lo-pad,y1=hi+pad;
 const X=g=>PL+g*(W-PL-PR),Y=v=>PT+(1-(v-y0)/(y1-y0))*(H-PT-PB),XG=g=>X(g/.6);
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%"><defs><linearGradient id="bl" x1="0" x2="1"><stop stop-color="#f472b6"/><stop offset="1" stop-color="#818cf8"/></linearGradient><linearGradient id="bf" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#818cf8" stop-opacity=".35"/><stop offset="1" stop-color="#818cf8" stop-opacity="0"/></linearGradient><filter id="gw"><feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>`;
 const step=Math.pow(10,Math.floor(Math.log10((y1-y0)/4))),tk=[1,2,2.5,5,10].map(m=>m*step).find(t=>(y1-y0)/t<=6);
 for(let v=Math.ceil(y0/tk)*tk;v<=y1;v+=tk)s+=`<line x1="${PL}" x2="${W-PR}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,${v===0?.25:.06})"/><text x="${PL-8}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="#61668c">${k$(v)}</text>`;
 for(let g=0;g<=.601;g+=.1)s+=`<text x="${X(g/.6)}" y="${H-10}" text-anchor="middle" font-size="11" fill="#61668c">${Math.round(g*100)}%</text>`;
 const path=a=>a.map((v,i)=>`${XG(G[i])},${Y(v)}`).join(' ');
 s+=`<polyline points="${path(alt)}" fill="none" stroke="#61668c" stroke-width="2" stroke-dasharray="5 4"/>`;
 s+=`<polygon points="${XG(0)},${Y(0)} ${path(cur)} ${XG(.6)},${Y(0)}" fill="url(#bf)" opacity=".6"/><polyline points="${path(cur)}" fill="none" stroke="${mode==='retainiq'?'url(#bl)':'#9aa0c3'}" stroke-width="3.4" filter="url(#gw)"/>`;
 s+=`<line x1="${XG(G[optI])}" x2="${XG(G[optI])}" y1="${PT}" y2="${H-PB}" stroke="#a3e635" stroke-dasharray="3 4" opacity=".7"/><text x="${XG(G[optI])+6}" y="${PT+12}" font-size="11" fill="#a3e635">profit-optimal</text>`;
 const i=+$('share').value;s+=`<circle cx="${XG(G[i])}" cy="${Y(cur[i])}" r="7" fill="#07050f" stroke="#fff" stroke-width="2.5" filter="url(#gw)"/></svg>`;
 $('budget').innerHTML=s;$('share').style.setProperty('--pct',i/60*100+'%');
 const n=Math.round(G[i]*S.n_current);$('b_n').textContent=n.toLocaleString()+' · '+i+'%';$('b_p').textContent=usd(cur[i]);$('b_p').style.color=cur[i]>=0?'var(--lime)':'var(--co)';
 $('b_s').textContent=Math.round(D.budget[mode==='retainiq'?'saves':'saves_risk'][i]).toLocaleString();$('b_r').textContent=k$(D.budget.revenue[i])+'/mo'}
$('share').value=optI;$('share').oninput=budget;document.querySelectorAll('#mode button').forEach(b=>b.onclick=()=>{mode=b.dataset.m;document.querySelectorAll('#mode button').forEach(x=>x.classList.toggle('on',x===b));budget()});budget();

/* ---------- quadrant ---------- */
(function(){const W=520,H=400,PL=50,PR=12,PT=12,PB=36,pts=D.scatter;const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
 const x1=Math.min(1,Math.max(...xs)*1.05),y0=Math.min(-0.05,Math.min(...ys)*1.1),y1=Math.max(...ys)*1.08;
 const X=v=>PL+v/x1*(W-PL-PR),Y=v=>PT+(1-(v-y0)/(y1-y0))*(H-PT-PB),mx=Math.max(...pts.map(p=>p[3]));
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%"><rect x="${PL}" y="${Y(y1)}" width="${W-PL-PR}" height="${Y(0.03)-Y(y1)}" fill="rgba(163,230,53,.05)"/><rect x="${PL}" y="${Y(-0.01)}" width="${W-PL-PR}" height="${Y(y0)-Y(-0.01)}" fill="rgba(251,191,36,.06)"/>`;
 s+=`<line x1="${PL}" x2="${W-PR}" y1="${Y(0)}" y2="${Y(0)}" stroke="rgba(255,255,255,.25)"/><line x1="${X(S.risk_cut)}" x2="${X(S.risk_cut)}" y1="${PT}" y2="${H-PB}" stroke="rgba(255,255,255,.15)" stroke-dasharray="3 4"/>`;
 [0,.25,.5,.75,1].filter(v=>v<=x1).forEach(v=>s+=`<text x="${X(v)}" y="${H-14}" text-anchor="middle" font-size="11" fill="#61668c">${pct(v)}</text>`);
 [y0,0,y1/2,y1].forEach(v=>s+=`<text x="${PL-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="#61668c">${(v*100).toFixed(0)}</text>`);
 s+=`<text x="${(PL+W)/2}" y="${H-1}" text-anchor="middle" font-size="11" fill="#9aa0c3">churn risk if we do nothing →</text><text transform="translate(12 ${(PT+H-PB)/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="#9aa0c3">uplift (pts) →</text>`;
 pts.forEach(p=>s+=`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${(1.6+5*Math.sqrt(p[3]/mx)).toFixed(1)}" fill="${SEG[p[2]]}" fill-opacity=".55"/>`);
 s+=`<text x="${W-PR-6}" y="${Y(y1)+16}" text-anchor="end" font-size="12" font-weight="700" fill="#a3e635">PERSUADABLES</text><text x="${W-PR-6}" y="${Y(y0)-8}" text-anchor="end" font-size="12" font-weight="700" fill="#fbbf24">SLEEPING DOGS</text>`;
 $('quad').innerHTML=s+'</svg>';$('segleg').innerHTML=Object.entries(SEG).map(([k,c])=>`<span><i style="background:${c}"></i>${k} · ${(S.segments[k]||0).toLocaleString()}</span>`).join('')})();

/* ---------- validation ---------- */
(function(){const rows=[['retainiq picks',E.retainiq,'#f472b6'],['churn-risk picks',E.risk,'#61668c'],['everyone',E.everyone,'#22d3ee']];const mx=Math.max(...rows.map(r=>r[1].churn_cut+2*r[1].churn_cut_se));
 $('valid').innerHTML=`<div style="overflow-x:auto"><table style="font-size:12.5px"><thead><tr><th>Who gets the offer</th><th style="width:34%">Churn cut by offer</th><th class="r">Saves per 1k</th><th class="r">MRR kept / offer</th></tr></thead><tbody>`+rows.map(([n,e,c])=>`<tr><td><b>${n}</b><div class="sub">${e.n.toLocaleString()} customers</div></td><td><div class="bar"><i style="width:${e.churn_cut/mx*100}%;background:${c};box-shadow:0 0 12px ${c}"></i></div><span class="num" style="font-size:12px">${pp(e.churn_cut)} <span class="sub">± ${pp(e.churn_cut_se)}</span></span></td><td class="r num">${Math.round(e.saves_per_1000)}</td><td class="r num">${usd(e.mrr_per_offer)}<div class="sub">${usd(e.mrr_lo)} – ${usd(e.mrr_hi)}</div></td></tr>`).join('')+'</tbody></table></div>'+
 `<p class="method" style="margin-top:12px">Same budget for each rule (${pct(S.target_share_test,1)} of customers). Every number is a difference between randomized offer and no-offer customers <b>inside</b> the selected group, on data no model saw. Retained-MRR intervals are wide because a few large accounts dominate revenue; customer counts are measured far more precisely.</p>`})();

/* ---------- benchmark ---------- */
(function(){if(!B){$('bm_t').textContent='Where the gains come from';$('bench').innerHTML='<p class="method">Ground truth is only known for simulated data. On your data the randomized validation on the left is the evidence.</p>';return}
 $('bm_s').textContent='simulation only: true effects known · same budget for every rule';const rules=Object.entries(B.capture).filter(([k])=>k!=='everyone');const col={retainiq:'#f472b6','uplift only':'#818cf8','churn risk':'#61668c',random:'#fb7185'};
 const mn=Math.min(0,...rules.map(r=>r[1])),mx=1,W=520,rh=40,L=120,Xs=v=>L+(v-mn)/(mx-mn)*(W-L-70);let s=`<svg viewBox="0 0 ${W} ${rules.length*rh+50}" width="100%">`;
 rules.forEach(([k,v],i)=>{const y=i*rh+10,x0=Xs(0),x1=Xs(v);s+=`<text x="${L-10}" y="${y+18}" text-anchor="end" font-size="12.5" fill="${k==='retainiq'?'#eef0fb':'#9aa0c3'}" font-weight="${k==='retainiq'?700:400}">${k}</text><rect x="${Math.min(x0,x1)}" y="${y+5}" width="${Math.abs(x1-x0)}" height="20" rx="5" fill="${col[k]}" opacity=".9"><animate attributeName="width" from="0" to="${Math.abs(x1-x0)}" dur=".9s" fill="freeze"/></rect><text x="${Math.max(x0,x1)+6}" y="${y+20}" font-size="12" fill="#eef0fb" class="num">${pct(v)}</text>`});
 s+=`<line x1="${Xs(0)}" x2="${Xs(0)}" y1="4" y2="${rules.length*rh+8}" stroke="rgba(255,255,255,.3)"/><line x1="${Xs(1)}" x2="${Xs(1)}" y1="4" y2="${rules.length*rh+8}" stroke="#a3e635" stroke-dasharray="3 4"/><text x="${Xs(1)}" y="${rules.length*rh+24}" text-anchor="middle" font-size="11" fill="#a3e635">oracle = ${k$(B.oracle_profit)}</text></svg>`;
 $('bench').innerHTML=s+`<p class="method">Share of the best achievable profit each targeting rule captures when ${B.k.toLocaleString()} of ${B.n.toLocaleString()} customers are contacted. Offering to everyone would capture <b style="color:var(--co)">${pct(B.capture.everyone)}</b>: the discount given to customers who would have stayed anyway costs far more than the saves. Estimated uplift correlates ${B.tau_corr.toFixed(2)} with the true effect.</p>`})();

/* ---------- qini ---------- */
(function(){const W=560,H=300,PL=56,PR=12,PT=12,PB=32,gx=D.qini_grid,cols={'S-learner':'#22d3ee','T-learner':'#fbbf24','X-learner':'#a3e635','DR-learner':'#fb7185'};
 const vals=Object.values(D.qini).flat().concat(D.qini_random),y0=Math.min(0,...vals),y1=Math.max(...vals)*1.08,X=g=>PL+g*(W-PL-PR),Y=v=>PT+(1-(v-y0)/(y1-y0))*(H-PT-PB);
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%"><defs><linearGradient id="ql" x1="0" x2="1"><stop stop-color="#f472b6"/><stop offset="1" stop-color="#818cf8"/></linearGradient></defs>`;
 [0,.25,.5,.75,1].forEach(g=>s+=`<text x="${X(g)}" y="${H-10}" text-anchor="middle" font-size="11" fill="#61668c">${g*100}%</text>`);[0,y1/2,y1].forEach(v=>s+=`<line x1="${PL}" x2="${W-PR}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,.06)"/><text x="${PL-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="#61668c">${(v*100).toFixed(1)}%</text>`);
 const pl=(a,c,w,d)=>`<polyline points="${a.map((v,i)=>X(gx[i])+','+Y(v)).join(' ')}" fill="none" stroke="${c}" stroke-width="${w}" ${d?'stroke-dasharray="5 4"':''}/>`;
 s+=pl(D.qini_random,'#61668c',1.6,1);for(const k in D.qini)if(cols[k])s+=pl(D.qini[k],cols[k],1.6);for(const k in D.qini)if(!cols[k])s+=pl(D.qini[k],'url(#ql)',3.4);
 $('qini').innerHTML=s+'</svg>';$('qleg').innerHTML=Object.keys(D.qini).map(k=>`<span><i style="background:${cols[k]||'linear-gradient(90deg,#f472b6,#818cf8)'}"></i>${k}</span>`).join('')+'<span><i style="background:#61668c"></i>random</span>';
 $('learn').innerHTML=D.learners.map(l=>`<tr style="${l.selected?'background:linear-gradient(90deg,rgba(244,114,182,.12),transparent)':''}"><td><b>${esc(l.learner)}</b>${l.selected?' <span class="pill" style="color:#f472b6;border-color:#f472b655">used</span>':''}</td><td class="r num">${(l.qini_val*1000).toFixed(2)}</td><td class="r num">${(l.qini_test*1000).toFixed(2)}</td><td class="r num">${pp(l.uplift_top20_test)}</td><td class="r num">${l.calib_slope==null?'—':l.calib_slope.toFixed(2)}</td></tr>`).join('');
 $('learn_note').innerHTML=`Qini ×1000. Each learner's raw effects are linearly calibrated against doubly-robust pseudo-outcomes on validation (slope &lt; 1 = shrunk). The ensemble averages all four; their disagreement is the uncertainty the targeting rule penalizes. Targeting the top 20% gives a <b>${pp(S.uplift_top20)}</b> churn cut vs <b>${pp(S.ate)}</b> on average.`})();

/* ---------- calibration ---------- */
(function(){const W=360,H=250,P=36,rel=D.reliability,mx=Math.max(...rel.map(r=>Math.max(r.predicted,r.observed)))*1.08,X=v=>P+v/mx*(W-P-10),Y=v=>H-P+-(v/mx)*(H-P-10);
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%"><line x1="${X(0)}" y1="${Y(0)}" x2="${X(mx)}" y2="${Y(mx)}" stroke="rgba(255,255,255,.25)" stroke-dasharray="4 4"/>`;
 [0,mx/2,mx].forEach(v=>s+=`<text x="${X(v)}" y="${H-14}" text-anchor="middle" font-size="10.5" fill="#61668c">${pct(v)}</text><text x="${P-5}" y="${Y(v)+4}" text-anchor="end" font-size="10.5" fill="#61668c">${pct(v)}</text>`);
 s+=`<polyline points="${rel.map(r=>X(r.predicted)+','+Y(r.observed)).join(' ')}" fill="none" stroke="#818cf8" stroke-width="2.6"/>`+rel.map(r=>`<circle cx="${X(r.predicted)}" cy="${Y(r.observed)}" r="4.5" fill="#f472b6"/>`).join('');
 s+=`<text x="${W/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#9aa0c3">predicted churn</text></svg>`;$('cal').innerHTML=s;$('cal_s').textContent='observed vs predicted, 10 bins';
 const m=D.risk_metrics;$('riskm').innerHTML=[['ROC-AUC',m.auc.toFixed(3),m.auc_logit.toFixed(3)],['PR-AUC',m.pr_auc.toFixed(3),m.pr_auc_logit.toFixed(3)],['ECE',m.ece.toFixed(4),m.ece_logit.toFixed(4)],['Lift @ top 10%',m.lift_top10.toFixed(2)+'×','']].map(r=>`<tr><td>${r[0]}</td><td class="r num"><b>${r[1]}</b></td><td class="r num sub">${r[2]?'logit '+r[2]:''}</td></tr>`).join('')})();

/* ---------- survival ---------- */
(function(){const W=360,H=280,P=36,m=D.survival.months,T=D.survival.terciles,c={low:'#34d399',mid:'#fbbf24',high:'#fb7185'},lo=Math.min(...Object.values(T).flat())*0.95,X=v=>P+(v-1)/(m.length-1)*(W-P-10),Y=v=>10+(1-(v-lo)/(1-lo))*(H-P-10);
 let s=`<svg viewBox="0 0 ${W} ${H}" width="100%">`;[lo,(1+lo)/2,1].forEach(v=>s+=`<line x1="${P}" x2="${W-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="rgba(255,255,255,.06)"/><text x="${P-5}" y="${Y(v)+4}" text-anchor="end" font-size="10.5" fill="#61668c">${pct(v)}</text>`);
 [1,4,8,12].forEach(v=>s+=`<text x="${X(v)}" y="${H-14}" text-anchor="middle" font-size="10.5" fill="#61668c">${v}m</text>`);
 for(const k in T)s+=`<polyline points="${T[k].map((v,i)=>X(m[i])+','+Y(v)).join(' ')}" fill="none" stroke="${c[k]}" stroke-width="2.6"/>`;
 s+=`<polyline points="${D.survival.pred.slice(0,m.length).map((v,i)=>X(m[i])+','+Y(v)).join(' ')}" fill="none" stroke="#eef0fb" stroke-width="1.6" stroke-dasharray="5 4"/><text x="${W/2}" y="${H-1}" text-anchor="middle" font-size="10.5" fill="#9aa0c3">months since campaign (Kaplan-Meier)</text></svg>`;
 $('surv').innerHTML=s;$('surv_s').textContent="Harrell's C = "+D.survival.c_index.toFixed(3)})();

/* ---------- importance ---------- */
(function(){const r=D.importance.risk||[],u=D.importance.uplift||[],mr=Math.max(...r.map(d=>d.v)),mu=Math.max(...u.map(d=>d.v),1e-9);
 const block=(t,a,m,c)=>`<div style="margin-bottom:12px"><div class="lb" style="margin-bottom:8px;color:${c}">${t}</div>`+a.slice(0,7).map(d=>`<div style="display:grid;grid-template-columns:42% 1fr;gap:8px;align-items:center;margin-bottom:6px;font-size:12px"><span style="color:#c7cbe8;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(d.label)}</span><div class="bar"><i style="width:${d.v/m*100}%;background:${c};box-shadow:0 0 10px ${c}"></i></div></div>`).join('')+'</div>';
 $('imp').innerHTML=block('Drives churn risk',r,mr,'#fb7185')+block('Makes the offer work (uplift)',u,mu,'#a3e635')})();

/* ---------- action list ---------- */
function act(){const q=$('q').value.toLowerCase();$('act').innerHTML=D.top.filter(r=>!q||JSON.stringify(r).toLowerCase().includes(q)).slice(0,120).map(r=>`<tr><td class="num sub">${r.rank}</td><td><b>${esc(r.customer_id)}</b><div class="sub">${esc(r.contract||'')} · ${esc(r.region||'')}</div></td><td>${esc(r.plan||'')}</td><td class="r num">${usd(r.mrr||0)}</td><td class="r num">${pct(r.churn_risk)}</td><td class="r num">${pp(r.uplift)}<div class="sub">± ${pp(r.uplift_sd)}</div></td><td><span class="pill" style="color:${SEG[r.segment]};border-color:${SEG[r.segment]}55">${esc(r.segment)}</span></td><td class="r num" style="color:var(--lime);font-weight:650">${usd(r.expected_profit)}</td><td class="why">${esc(r.risk_drivers).split('; ').join('<br>')}</td><td class="why">${esc(r.save_drivers).split('; ').join('<br>')}</td></tr>`).join('')}
$('q').oninput=act;act();

/* ---------- drift + method ---------- */
$('drift').innerHTML=D.drift.map(d=>{const c=d.psi>.25?'#fb7185':d.psi>.1?'#fbbf24':'#34d399';return`<tr><td>${esc(d.feature)}</td><td class="r num">${d.psi.toFixed(4)}</td><td><span class="pill" style="color:${c};border-color:${c}55">${d.psi>.25?'shifted':d.psi>.1?'watch':'stable'}</span></td></tr>`}).join('');
const ec=D.economics;$('method').innerHTML=`<b>1 · Risk.</b> Gradient boosting trained on the control arm (risk if we do nothing), isotonic-calibrated with 5-fold CV, benchmarked against regularized logistic regression. <b>2 · Uplift.</b> S-, T-, X- and DR-learners estimate how much the offer changes each customer's churn probability; each is calibrated on held-out doubly-robust pseudo-outcomes, then ensembled. <b>3 · Lifetime.</b> A discrete-time hazard model (person-period expansion, right-censoring handled exactly) gives each customer's expected remaining months; value of a save = ${pct(ec.margin)} margin × MRR × lifetime (capped at ${ec.lifetime_cap_months} months). <b>4 · Decision.</b> Expected profit = (uplift − ${ec.uncertainty_penalty}×learner disagreement) × value − offer cost on everyone who stays (${pct(ec.offer_discount)} off for ${ec.offer_months} months) − $${ec.contact_cost} contact. Contact everyone with positive expected profit. <b>5 · Proof.</b> On the held-out third of the randomized campaign, the doubly-robust off-policy profit difference vs churn-risk targeting is ${usd(S.dr_gap_mean)} per customer (90% CI ${usd(S.dr_gap_lo)} to ${usd(S.dr_gap_hi)}): dollar-weighted estimates are noisy at this sample size, which is why the validation table reports customer-level effects. Reason codes are exact TreeSHAP values; uplift reasons come from a surrogate that reproduces the ensemble with R² = ${S.surrogate_r2.toFixed(3)}.`;
</script></body></html>"""
