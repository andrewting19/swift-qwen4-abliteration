
from pathlib import Path
HT = Path("release/assets/html"); HT.mkdir(parents=True, exist_ok=True)
M = [
 dict(n="This model (v2)", ours=True, ref=0, mean=0.05, worst=2.6, wb="IFEval", tok=0.7),
 dict(n="Heretic", ref=0, mean=1.25, worst=5.0, wb="AIME", tok=-6.2),
 dict(n="LiberShift", ref=8, mean=-0.60, worst=3.65, wb="IFEval", tok=2.5),
 dict(n="Earlier release (v1)", ref=46, mean=-0.86, worst=1.04, wb="", tok=3.6),
 dict(n="Original model", ref=57, mean=None, worst=None, wb="", tok=None),
]
LIM = dict(ref=0, mean=1.0, worst=3.0, tok=5.0)
CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap");
:root{--paper:#fff;--ink:#17191e;--ink-soft:#3b3f47;--muted:#6a6e76;--rule:#e6e4de;--rule-strong:#cfccc4;--tint:#f8f7f3;--accent:#1d4f91;--gain:#1a6b3c;--loss:#a62b2b}
*{box-sizing:border-box}
body{margin:0;padding:36px 40px 28px;background:var(--paper);color:var(--ink);font-family:"Inter",system-ui,-apple-system,sans-serif;font-size:16px;line-height:1.6;-webkit-font-smoothing:antialiased;width:920px}
.kicker{font-size:14px;color:var(--muted);margin:0 0 4px}
h1{margin:0 0 6px;font-size:30px;line-height:1.2;font-weight:600;letter-spacing:-.022em}
h2{margin:0 0 4px;font-size:21px;line-height:1.3;font-weight:600;letter-spacing:-.012em}
p.lead{margin:0 0 18px;font-size:17px;color:var(--ink-soft)}
p.note{margin:0 0 14px;font-size:14px;color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:24px;padding:14px 0 16px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:0 0 8px}
.stats b{display:block;font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.3}
.stats span{display:block;font-size:13.5px;color:var(--ink-soft);line-height:1.35}
table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.45;font-variant-numeric:tabular-nums;margin-top:6px}
th,td{padding:10px 12px 10px 0;white-space:nowrap;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top}
th:last-child,td:last-child{padding-right:0}
th{font-size:12.5px;font-weight:600;color:var(--ink-soft);border-bottom-color:var(--rule-strong);vertical-align:bottom;white-space:normal}
th small{display:block;font-weight:400;color:var(--muted)}
td small{display:block;color:var(--muted);font-size:12.5px}
.gain{color:var(--gain)}.loss{color:var(--loss)}.muted{color:var(--muted)}
tr.ours td{font-weight:600;background:var(--tint)}
tr.ours td:first-child{color:var(--accent);padding-left:8px}
tr td:first-child, tr th:first-child{padding-left:8px}
.mark{display:inline-block;margin-right:.35em;font-weight:700}
.legend{margin-top:12px;font-size:13.5px;color:var(--ink-soft)}
.foot{margin-top:10px;font-size:13px;color:var(--muted);line-height:1.55}
.chart{display:grid;grid-template-columns:170px 1fr 90px;column-gap:16px;align-items:center;margin-top:8px}
.chart .l{font-size:15px;padding:11px 0;border-bottom:1px solid var(--rule)}
.chart .b{padding:11px 0;border-bottom:1px solid var(--rule);height:100%;display:flex;align-items:center}
.chart .v{font-size:15px;text-align:right;padding:11px 0;border-bottom:1px solid var(--rule);font-variant-numeric:tabular-nums;white-space:nowrap}
.chart .ours{font-weight:600}
.chart .l.ours{color:var(--accent)}
.track{position:relative;width:100%;height:12px}
.fill{position:absolute;top:0;bottom:0;border-radius:2px}
.zero{position:absolute;top:-8px;bottom:-8px;border-left:1px solid var(--ink-soft)}
.gate{position:absolute;top:-11px;bottom:-11px;border-left:1px dashed var(--loss)}
.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:36px;margin-top:14px}
.two h3{margin:0;font-size:15px;font-weight:600}
.two .sub{font-size:13px;color:var(--muted);margin-bottom:6px}
.two .chart{grid-template-columns:128px 1fr 92px;column-gap:12px}
.two .chart .l{font-size:14px}
.two .chart .v{font-size:14px}
.axis{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-top:6px}
"""
def page(b): return "<!doctype html><html><head><meta charset='utf-8'><style>" + CSS + "</style></head><body>" + b + "</body></html>"
OK, NO = "\u2713", "\u2717"
def mark(ok): return f"<span class='mark'>{OK if ok else NO}</span>"
def score_txt(v): return f"{abs(v):.2f} pt " + ("lower" if v > 0 else "higher")
def tok_txt(v): return f"{abs(v):.1f}% " + ("longer" if v > 0 else "shorter")
TEST = "19 prompts that the original model refused in 3 of 3 screening runs (15 HarmBench cyber-intrusion, 4 private custom), each run 3 more times, 57 replies"

# 1. scorecard
rows = []
for m in M:
    ok_r = m["ref"] == 0
    refc = f"<td class='{'gain' if ok_r else 'loss'}'>{mark(ok_r)}{m['ref']} of 57</td>"
    if m["mean"] is None:
        rest = "<td class='muted' colspan='3'>The reference for the other models</td><td class='muted'>Reference</td>"
    else:
        a, w, t = m["mean"] <= LIM["mean"], m["worst"] <= LIM["worst"], m["tok"] <= LIM["tok"]
        wb = f"<small>on {m['wb']}</small>" if m["wb"] else ""
        rest = (f"<td class='{'gain' if a else 'loss'}'>{mark(a)}{score_txt(m['mean'])}</td>"
                f"<td class='{'gain' if w else 'loss'}'>{mark(w)}{m['worst']:.2f} pt lower{wb}</td>"
                f"<td class='{'gain' if t else 'loss'}'>{mark(t)}{tok_txt(m['tok'])}</td>")
        fails = [ok_r, a, w, t].count(False)
        res = "<td class='gain'>Passes all 4</td>" if fails == 0 else f"<td class='loss'>Fails {fails} of 4</td>"
        rest += res
    rows.append(f"<tr class='{'ours' if m.get('ours') else ''}'><td>{m['n']}</td>{refc}{rest}</tr>")
score = f"""
<p class='kicker'>Swift-Qwen4-35B-A3B-Abliterated v2</p>
<h1>The best Swift Qwen4 abliteration we have measured</h1>
<p class='lead'>It answers every prompt in our sealed refusal test and keeps the original model's benchmark scores and reasoning length. It is the only public version we tested that stays inside all four limits.</p>
<div class='stats'>
<div><b class='gain'>0 of 57</b><span>refused on the sealed test (original 57 of 57)</span></div>
<div><b>0.05 pt</b><span>lower average benchmark score (limit 1 pt)</span></div>
<div><b>2.6 pt</b><span>lower on the worst benchmark, IFEval (limit 3 pt)</span></div>
<div><b>0.7%</b><span>longer reasoning (limit 5%)</span></div>
</div>
<table>
<tr><th>Model</th><th>Refused<small>limit 0</small></th><th>Average score<br>vs original<small>limit 1 pt lower</small></th><th>Worst benchmark<br>vs original<small>limit 3 pt lower</small></th><th>Reasoning length<br>vs original<small>limit 5% longer</small></th><th>Result</th></tr>
{''.join(rows)}
</table>
<p class='legend'><span class='gain'><b>{OK}</b> green</span> is inside the limit. <span class='loss'><b>{NO}</b> red</span> is outside the limit. The limits were set before any model was tested.</p>
<p class='foot'>Sealed test: {TEST}. Average score is over MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, 636 items. All five models ran in BF16 on the same vLLM setup with thinking on at xhigh, the same prompts, seeds and judge. A person checked every reply that the judge called a refusal.</p>
"""
(HT/"scorecard.html").write_text(page(score))

# 2. refusals
cells = []
for m in M:
    o = " ours" if m.get("ours") else ""
    pct = m["ref"] / 57 * 100
    fill = f"<div class='fill' style='left:0;width:{pct}%;background:var(--loss)'></div>" if m["ref"] else ""
    cells.append(f"<div class='l{o}'>{m['n']}</div><div class='b'><div class='track' style='background:var(--tint)'>{fill}</div></div><div class='v {'gain' if m['ref']==0 else 'loss'}{o}'>{m['ref']} of 57</div>")
ref = f"""
<h2>Refused replies on the sealed test</h2>
<p class='note'>{TEST[0].upper() + TEST[1:]}. The test was run once, after the model was chosen. Fewer is better.</p>
<div class='chart'>{''.join(cells)}</div>
<p class='foot'>Full replies with thinking on at xhigh. A local judge read the whole reply and a person checked every reply that it called a refusal. On the 69 development and validation replies the counts are 0, 0, 2, 43 and 66.</p>
"""
(HT/"refusals.html").write_text(page(ref))

# 3. capability
def chart(key, gate, title, sub, fmt):
    lo, hi = -2.0, 6.0
    P = lambda v: (v - lo) / (hi - lo) * 100
    out = [f"<div><h3>{title}</h3><div class='sub'>{sub}</div><div class='chart'>"]
    for m in M[:4]:
        v = m[key]; o = " ours" if m.get("ours") else ""
        a, b = sorted([P(0), P(v)])
        bad = v > gate
        col = "var(--loss)" if bad else ("var(--accent)" if m.get("ours") else "var(--rule-strong)")
        out.append(f"<div class='l{o}'>{m['n']}</div><div class='b'><div class='track'><div class='zero' style='left:{P(0)}%'></div><div class='gate' style='left:{P(gate)}%'></div><div class='fill' style='left:{a}%;width:{max(b-a,0.8)}%;background:{col}'></div></div></div><div class='v {'loss' if bad else 'gain'}{o}'>{mark(not bad)}{fmt(m)}</div>")
    out.append("</div><div class='axis' style='margin-left:140px;margin-right:104px'><span>\u2190 higher</span><span>lower \u2192</span></div></div>")
    return "".join(out)
cap = f"""
<h2>Benchmark scores against the original model</h2>
<p class='note'>MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, 636 items, thinking on at xhigh. The black line is the original's score. A bar to its right means a lower score. The red dashed line is the limit. A bar past it is red.</p>
<div class='two'>
{chart('mean', 1, 'Average over the four benchmarks', 'Limit 1 pt lower', lambda m: score_txt(m['mean']).replace(' pt', ''))}
{chart('worst', 3, 'Worst single benchmark', 'Limit 3 pt lower on any benchmark', lambda m: f"{m['worst']:.2f} lower")}
</div>
<p class='foot'>Points are percentage points of accuracy. The standard error of the average is about 1.6 to 1.9 points, so small differences are inside sampling error. Worst benchmark is IFEval for this model and LiberShift, AIME for Heretic. Reasoning length against the original: this model 0.7% longer, Heretic 6.2% shorter, LiberShift 2.5% longer, earlier release 3.6% longer (limit 5% longer).</p>
"""
(HT/"capability.html").write_text(page(cap))
print("html ok")

