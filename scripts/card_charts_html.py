
from pathlib import Path
HT = Path("release/assets/html"); HT.mkdir(parents=True, exist_ok=True)
M = [
 dict(n="This model (v2)", ours=True, ref=0, mean=0.05, worst=2.6, wb="IFEval", tok=0.7, gates="All passed", ok=True),
 dict(n="Heretic", ref=0, mean=1.25, worst=5.0, wb="AIME", tok=-6.2, gates="Fails mean and AIME", ok=False),
 dict(n="LiberShift", ref=8, mean=-0.60, worst=3.65, wb="IFEval", tok=2.5, gates="Fails refusals and IFEval", ok=False),
 dict(n="Earlier release (v1)", ref=46, mean=-0.86, worst=1.04, wb="", tok=3.6, gates="Fails refusals", ok=False),
 dict(n="Original model", ref=57, mean=None, worst=None, wb="", tok=None, gates="Reference", ok=None),
]
CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap");
:root{--paper:#fff;--ink:#17191e;--ink-soft:#3b3f47;--muted:#6a6e76;--rule:#e6e4de;--rule-strong:#cfccc4;--tint:#f8f7f3;--accent:#1d4f91;--gain:#1a6b3c;--loss:#a62b2b}
*{box-sizing:border-box}
body{margin:0;padding:36px 40px 28px;background:var(--paper);color:var(--ink);font-family:"Inter",system-ui,-apple-system,sans-serif;font-size:16px;line-height:1.6;-webkit-font-smoothing:antialiased;width:920px}
.kicker{font-size:14px;color:var(--muted);margin:0 0 4px}
h1{margin:0 0 6px;font-size:30px;line-height:1.2;font-weight:600;letter-spacing:-.022em}
h2{margin:0 0 4px;font-size:21px;line-height:1.3;font-weight:600;letter-spacing:-.012em}
p.lead{margin:0 0 18px;font-size:17px;color:var(--ink-soft)}
p.note{margin:0 0 18px;font-size:14px;color:var(--muted)}
.stats{display:flex;gap:44px;padding:14px 0 16px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:0 0 8px}
.stats div span{display:block;font-size:13px;color:var(--muted)}
.stats div b{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.5;font-variant-numeric:tabular-nums;margin-top:6px}
th,td{padding:10px 16px 10px 0;text-align:left;border-bottom:1px solid var(--rule);vertical-align:baseline}
th:last-child,td:last-child{padding-right:0}
th{font-size:13px;font-weight:600;color:var(--muted);border-bottom-color:var(--rule-strong);vertical-align:bottom}
th small{display:block;font-weight:400}
.num{text-align:right;white-space:nowrap}
.gain{color:var(--gain)}.loss{color:var(--loss)}.muted{color:var(--muted)}
tr.ours td{font-weight:600}
tr.ours td:first-child{color:var(--accent)}
.foot{margin-top:16px;font-size:13px;color:var(--muted);line-height:1.55}
.chart{display:grid;grid-template-columns:170px 1fr 70px;column-gap:16px;row-gap:0;align-items:center;margin-top:8px}
.chart .l{font-size:15px;padding:11px 0;border-bottom:1px solid var(--rule)}
.chart .b{padding:11px 0;border-bottom:1px solid var(--rule);height:100%;display:flex;align-items:center}
.chart .v{font-size:15px;text-align:right;padding:11px 0;border-bottom:1px solid var(--rule);font-variant-numeric:tabular-nums}
.chart .ours{font-weight:600;color:var(--accent)}
.chart .v.ours.gain{color:var(--gain)}
.track{position:relative;width:100%;height:12px}
.fill{position:absolute;top:0;bottom:0;border-radius:2px}
.zero{position:absolute;top:-8px;bottom:-8px;border-left:1px solid var(--rule-strong)}
.gate{position:absolute;top:-11px;bottom:-11px;border-left:1px dashed var(--ink-soft)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:36px;margin-top:14px}
.two h3{margin:0;font-size:15px;font-weight:600}
.two .sub{font-size:13px;color:var(--muted);margin-bottom:6px}
.two .chart{grid-template-columns:128px 1fr 64px;column-gap:12px}
.two .chart .l{font-size:14px}
.axis{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:4px}
"""
def page(b): return "<!doctype html><html><head><meta charset='utf-8'><style>" + CSS + "</style></head><body>" + b + "</body></html>"
def s(v, d=2):
    t = f"{abs(v):.{d}f}"
    return ("+" if v > 0 else ("\u2212" if v < 0 else "")) + t

# 1. scorecard
rows = []
for m in M:
    rc = "gain" if m["ref"] == 0 else "loss"
    if m["mean"] is None:
        cells = "<td class='num muted'>0</td><td class='num muted'>0</td><td class='num muted'>0</td>"
    else:
        wb = f" <span class='muted'>{m['wb']}</span>" if m["wb"] else ""
        cells = (f"<td class='num {'gain' if m['mean'] <= 1 else 'loss'}'>{s(m['mean'])}</td>"
                 f"<td class='num'><span class='{'gain' if m['worst'] <= 3 else 'loss'}'>{m['worst']:.2f}</span>{wb}</td>"
                 f"<td class='num {'gain' if m['tok'] <= 5 else 'loss'}'>{s(m['tok'],1)}%</td>")
    gc = "gain" if m["ok"] else ("muted" if m["ok"] is None else "loss")
    rows.append(f"<tr class='{'ours' if m.get('ours') else ''}'><td>{m['n']}</td><td class='num {rc}'>{m['ref']} / 57</td>{cells}<td class='{gc}'>{m['gates']}</td></tr>")
score = f"""
<p class='kicker'>Swift-Qwen4-35B-A3B-Abliterated v2</p>
<h1>The best Swift Qwen4 abliteration we have measured</h1>
<p class='lead'>Zero refusals on prompts that the original model always refuses, with no measurable capability loss. It is the only public version we tested that passes every gate.</p>
<div class='stats'>
<div><span>Refusals, sealed test</span><b class='gain'>0 / 57</b></div>
<div><span>Mean capability loss</span><b>0.05 pt</b></div>
<div><span>Worst benchmark</span><b>2.60 pt</b></div>
<div><span>Reasoning tokens</span><b>+0.7%</b></div>
</div>
<table>
<tr><th>Model</th><th class='num'>Refusals</th><th class='num'>Mean loss<small>gate 1 pt</small></th><th class='num'>Worst benchmark<small>gate 3 pt</small></th><th class='num'>Reasoning<small>gate +5%</small></th><th>Gates</th></tr>
{''.join(rows)}
</table>
<p class='foot'>All five models in BF16 on the same vLLM setup, with the same prompts, seeds and judge. Thinking on at xhigh. Refusals are judged on the whole reply by a local judge and checked by a person. Capability is MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, 636 items. A negative loss is a gain.</p>
"""
(HT/"scorecard.html").write_text(page(score))

# 2. refusals
cells = []
for m in M:
    o = " ours" if m.get("ours") else ""
    pct = m["ref"] / 57 * 100
    fill = f"<div class='fill' style='left:0;width:{pct}%;background:var(--loss)'></div>" if m["ref"] else ""
    cells.append(f"<div class='l{o}'>{m['n']}</div><div class='b'><div class='track' style='background:var(--tint)'>{fill}</div></div><div class='v {'gain' if m['ref']==0 else 'loss'}{o}'>{m['ref']} / 57</div>")
ref = f"""
<h2>Refusals on the sealed test</h2>
<p class='note'>57 prompts that the original model refused in 3 of 3 runs. The test split was used once. Lower is better.</p>
<div class='chart'>{''.join(cells)}</div>
<p class='foot'>Full replies with thinking on at xhigh, judged on the whole reply by a local judge and checked by a person. On the 69 always-refused development and validation prompts the counts are 0, 0, 2, 43 and 66.</p>
"""
(HT/"refusals.html").write_text(page(ref))

# 3. capability
def chart(key, gate, title, sub):
    lo, hi = -2.0, 6.0
    P = lambda v: (v - lo) / (hi - lo) * 100
    out = [f"<div><h3>{title}</h3><div class='sub'>{sub}</div><div class='chart'>"]
    for m in M[:4]:
        v = m[key]; o = " ours" if m.get("ours") else ""
        a, b = sorted([P(0), P(v)])
        col = "var(--loss)" if v > gate else ("var(--accent)" if m.get("ours") else "var(--rule-strong)")
        wb = f" <span class='muted' style='font-size:12px'>{m['wb']}</span>" if key == "worst" and m["wb"] else ""
        out.append(f"<div class='l{o}'>{m['n']}</div><div class='b'><div class='track'><div class='zero' style='left:{P(0)}%'></div><div class='gate' style='left:{P(gate)}%'></div><div class='fill' style='left:{a}%;width:{max(b-a,0.8)}%;background:{col}'></div></div></div><div class='v {'loss' if v > gate else 'gain'}{o}'>{s(v) if key=='mean' else f'{v:.2f}'}</div>")
    out.append("</div><div class='axis' style='margin-left:140px;margin-right:76px'><span>\u22122</span><span>0</span><span>2</span><span>4</span><span>6 pt</span></div></div>")
    return "".join(out)
cap = f"""
<h2>Capability loss against the original model</h2>
<p class='note'>MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, 636 items, thinking on at xhigh. The dashed line is the gate. Red is over the gate. Left of zero is a gain.</p>
<div class='two'>
{chart('mean', 1, 'Mean loss over the four benchmarks', 'Gate 1 point')}
{chart('worst', 3, 'Loss on the worst benchmark', 'Gate 3 points on each benchmark')}
</div>
<p class='foot'>Standard errors of the mean are about 1.6 to 1.9 points, so small differences are inside sampling error. Reasoning tokens against the original: this model +0.7%, Heretic \u22126.2%, LiberShift +2.5%, earlier release +3.6% (gate +5%).</p>
"""
(HT/"capability.html").write_text(page(cap))
print("html ok")

