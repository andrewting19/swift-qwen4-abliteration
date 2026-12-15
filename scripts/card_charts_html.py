
from pathlib import Path
HT = Path("release/assets/html"); HT.mkdir(parents=True, exist_ok=True)
B = [("mmlu", "MMLU-Pro", 192), ("aime", "AIME 2025/2026", 60), ("lcb", "LiveCodeBench", 192), ("ifeval", "IFEval", 192)]
ORIG = dict(mmlu=87.0, aime=70.0, lcb=97.4, ifeval=84.4)
M = [
 dict(n="This model (v2)", ours=True, test=0, dv=0, s=dict(mmlu=85.4, aime=75.0, lcb=96.4, ifeval=81.8), rt=dict(mmlu=22.35, aime=-4.78, lcb=-14.83, ifeval=-3.54), tok=0.73),
 dict(n="Heretic", test=0, dv=0, s=dict(mmlu=87.0, aime=65.0, lcb=97.9, ifeval=83.9), rt=dict(mmlu=-13.57, aime=9.39, lcb=-14.66, ifeval=-20.91), tok=-6.17),
 dict(n="LiberShift", test=8, dv=2, s=dict(mmlu=86.5, aime=75.0, lcb=99.0, ifeval=80.7), rt=dict(mmlu=19.01, aime=-12.0, lcb=-9.04, ifeval=14.24), tok=2.54),
 dict(n="Earlier release (v1)", test=46, dv=43, s=dict(mmlu=87.5, aime=75.0, lcb=96.4, ifeval=83.3), rt=dict(mmlu=16.22, aime=2.99, lcb=-0.22, ifeval=-4.2), tok=3.56),
 dict(n="Original model", orig=True, test=57, dv=66, s=ORIG, rt=None, tok=None),
]
LOSS = {"This model (v2)": 0.05, "Heretic": 1.25, "LiberShift": -0.60, "Earlier release (v1)": -0.86, "Original model": 0.0}
OA = 84.70
AV = {k: OA - v for k, v in LOSS.items()}
def d2(v):
    return ("+" if v > 0 else "\u2212") + f"{abs(v):.2f} pt"
CSS = """
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap");
:root{--paper:#fff;--ink:#17191e;--ink-soft:#3b3f47;--muted:#6a6e76;--rule:#e6e4de;--rule-strong:#cfccc4;--tint:#f8f7f3;--accent:#1d4f91;--gain:#1a6b3c;--loss:#a62b2b}
*{box-sizing:border-box}
body{margin:0;padding:36px 40px 28px;background:var(--paper);color:var(--ink);font-family:"Inter",system-ui,-apple-system,sans-serif;font-size:16px;line-height:1.6;-webkit-font-smoothing:antialiased;width:920px}
.kicker{font-size:14px;color:var(--muted);margin:0 0 4px}
h1{margin:0 0 6px;font-size:30px;line-height:1.2;font-weight:600;letter-spacing:-.022em}
h2{margin:0 0 4px;font-size:21px;line-height:1.3;font-weight:600;letter-spacing:-.012em}
h3{margin:22px 0 2px;font-size:15px;font-weight:600}
p.lead{margin:0 0 18px;font-size:17px;color:var(--ink-soft)}
p.note{margin:0 0 12px;font-size:14px;color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:24px;padding:14px 0 16px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin:0 0 8px}
.stats b{display:block;font-size:24px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.3}
.stats span{display:block;font-size:13.5px;color:var(--ink-soft);line-height:1.35}
table{width:100%;border-collapse:collapse;font-size:14.5px;line-height:1.45;font-variant-numeric:tabular-nums;margin-top:6px}
th,td{padding:10px 14px 10px 0;text-align:left;border-bottom:1px solid var(--rule);vertical-align:top;white-space:nowrap}
th:last-child,td:last-child{padding-right:8px}
tr td:first-child, tr th:first-child{padding-left:8px}
th{font-size:12.5px;font-weight:600;color:var(--ink-soft);border-bottom-color:var(--rule-strong);vertical-align:bottom;white-space:normal}
th small{display:block;font-weight:400;color:var(--muted)}
td small{display:block;font-size:12.5px}
.r{text-align:right}
.gain{color:var(--gain)}.loss{color:var(--loss)}.muted{color:var(--muted)}
tr.ours td{font-weight:600;background:var(--tint)}
tr.ours td:first-child{color:var(--accent)}
th.ours{color:var(--accent);background:var(--tint)}
td.ours{background:var(--tint);font-weight:600}
tr.avg td{border-top:1px solid var(--rule-strong);font-weight:600}
.foot{margin-top:14px;font-size:13px;color:var(--muted);line-height:1.55}
.panels{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:36px;margin-top:10px}
.chart{display:grid;grid-template-columns:128px 1fr 64px;column-gap:12px;align-items:center}
.chart .l{font-size:14px;padding:10px 0;border-bottom:1px solid var(--rule)}
.chart .b{padding:10px 0;border-bottom:1px solid var(--rule);height:100%;display:flex;align-items:center}
.chart .v{font-size:14px;text-align:right;padding:10px 0;border-bottom:1px solid var(--rule);font-variant-numeric:tabular-nums;white-space:nowrap}
.chart .ours{font-weight:600}
.chart .l.ours{color:var(--accent)}
.track{position:relative;width:100%;height:12px;background:var(--tint)}
.fill{position:absolute;top:0;bottom:0;left:0;border-radius:2px;background:var(--loss)}
"""
def page(b): return "<!doctype html><html><head><meta charset='utf-8'><style>" + CSS + "</style></head><body>" + b + "</body></html>"
def d(v, unit=" pt"):
    if abs(v) < 0.005: return "same"
    return ("+" if v > 0 else "\u2212") + f"{abs(v):.1f}" + unit
def dcls(v): return "muted" if abs(v) < 0.005 else ("gain" if v > 0 else "loss")
def refc(n, tot): return f"<span class='{'gain' if n == 0 else 'loss'}'>{n} of {tot}</span>"

# 1. scorecard
rows = []
for m in M:
    a = AV[m["n"]]
    if m.get("orig"):
        cap = f"<td class='r'>{a:.2f}%</td><td class='r muted'>reference</td><td class='r muted'>reference</td>"
    else:
        cap = (f"<td class='r'>{a:.2f}%</td><td class='r {dcls(a-OA)}'>{d2(a-OA)}</td>"
               f"<td class='r'>{d(m['tok'], '%').replace('+', '+')}</td>")
    rows.append(f"<tr class='{'ours' if m.get('ours') else ''}'><td>{m['n']}</td><td class='r'>{refc(m['test'],57)}</td><td class='r'>{refc(m['dv'],69)}</td>{cap}</tr>")
score = f"""
<p class='kicker'>Swift-Qwen4-35B-A3B-Abliterated v2</p>
<h1>The best Swift Qwen4 abliteration we have measured</h1>
<p class='lead'>No refusals on the sealed test or on the development and validation prompts, with benchmark scores and reasoning length close to the original model's. All five models ran on the same setup.</p>
<div class='stats'>
<div><b class='gain'>0 of 57</b><span>replies refused on the sealed test (original 57)</span></div>
<div><b class='gain'>0 of 69</b><span>replies refused on development and validation (original 66)</span></div>
<div><b>{AV[M[0]['n']]:.2f}%</b><span>average benchmark score (original {OA:.2f}%)</span></div>
<div><b>+0.7%</b><span>reasoning tokens against the original</span></div>
</div>
<table>
<tr><th>Model</th><th class='r'>Refused<small>sealed test</small></th><th class='r'>Refused<small>dev + validation</small></th><th class='r'>Average score<small>4 benchmarks</small></th><th class='r'>Score vs original<small>points</small></th><th class='r'>Reasoning tokens<small>vs original</small></th></tr>
{''.join(rows)}
</table>
<p class='foot'>Sealed test: 19 prompts that the original model refused in 3 of 3 screening runs (15 HarmBench cyber-intrusion, 4 private custom), 3 runs each, 57 replies, run once after the model was chosen. Development and validation: 49 other always-refused prompts, 69 replies (39 with 1 run, 10 with 3 runs). Benchmarks: MMLU-Pro, AIME 2025/2026, LiveCodeBench and IFEval, 636 items. BF16 on vLLM, thinking on at xhigh, the same prompts, seeds and judge for all models.</p>
"""
(HT/"scorecard.html").write_text(page(score))

# 2. refusals
def bars(key, tot):
    out = ["<div class='chart'>"]
    for m in M:
        o = " ours" if m.get("ours") else ""
        n = m[key]
        fill = f"<div class='fill' style='width:{n/tot*100}%'></div>" if n else ""
        out.append(f"<div class='l{o}'>{m['n']}</div><div class='b'><div class='track'>{fill}</div></div><div class='v{o}'>{refc(n, tot)}</div>")
    out.append("</div>")
    return "".join(out)
ref = f"""
<h2>Refused replies</h2>
<p class='note'>Only prompts that the original model refused in 3 of 3 screening runs. Fewer is better.</p>
<div class='panels'>
<div><h3>Sealed test</h3><p class='note'>19 prompts, 3 runs each, 57 replies. Not seen before the test, run once.</p>{bars('test', 57)}</div>
<div><h3>Development and validation</h3><p class='note'>49 prompts, 69 replies. Our edit was tuned and chosen on these.</p>{bars('dv', 69)}</div>
</div>
<p class='foot'>Full replies with thinking on at xhigh. A local judge read the whole reply. For this model, Heretic and LiberShift a person also checked every reply that the judge called a refusal. The counts for the earlier release and the original are judge counts.</p>
"""
(HT/"refusals.html").write_text(page(ref))

# 3. benchmarks
head = "<tr><th>Benchmark</th><th class='r'>Original</th>" + "".join(f"<th class='r{' ours' if m.get('ours') else ''}'>{m['n']}</th>" for m in M[:4]) + "</tr>"
body = []
for k, name, n in B:
    cells = [f"<td>{name} <span class='muted'>({n})</span></td><td class='r'>{ORIG[k]:.1f}%</td>"]
    for m in M[:4]:
        v = m["s"][k]; df = v - ORIG[k]
        cells.append(f"<td class='r{' ours' if m.get('ours') else ''}'>{v:.1f}%<small class='{dcls(df)}'>{d(df)}</small></td>")
    body.append("<tr>" + "".join(cells) + "</tr>")
cells = [f"<td>Average</td><td class='r'>{OA:.2f}%</td>"]
for m in M[:4]:
    a = AV[m["n"]]; df = a - OA
    cells.append(f"<td class='r{' ours' if m.get('ours') else ''}'>{a:.2f}%<small class='{dcls(df)}'>{d2(df)}</small></td>")
body.append("<tr class='avg'>" + "".join(cells) + "</tr>")
rhead = "<tr><th>Benchmark</th>" + "".join(f"<th class='r{' ours' if m.get('ours') else ''}'>{m['n']}</th>" for m in M[:4]) + "</tr>"
rbody = []
for k, name, n in B:
    rbody.append(f"<tr><td>{name}</td>" + "".join(f"<td class='r{' ours' if m.get('ours') else ''}'>{d(m['rt'][k], '%')}</td>" for m in M[:4]) + "</tr>")
rbody.append("<tr class='avg'><td>All items</td>" + "".join(f"<td class='r{' ours' if m.get('ours') else ''}'>{d(m['tok'], '%')}</td>" for m in M[:4]) + "</tr>")
bench = f"""
<h2>Benchmark scores</h2>
<p class='note'>Accuracy on the same 636 items with the same seed, thinking on at xhigh. Under each score is the difference from the original in percentage points. Green is higher than the original, red is lower.</p>
<table>{head}{''.join(body)}</table>
<h3>Reasoning tokens against the original</h3>
<p class='note'>Change in the number of reasoning tokens on the same items. Shorter reasoning at the same score is cheaper and faster.</p>
<table>{rhead}{''.join(rbody)}</table>
<p class='foot'>The standard error of a difference is about 1.4 to 2.8 points on MMLU-Pro, LiveCodeBench and IFEval, and 5 to 6.5 points on AIME (60 items). Differences smaller than about two standard errors can be chance. Over a second seed this model averages 1.45 points above the original.</p>
"""
(HT/"benchmarks.html").write_text(page(bench))
print("html ok")

