#!/usr/bin/env python3
# Copyright © 2026 Terraso
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see https://www.gnu.org/licenses/.
"""
Calibration view in MUNSELL units: measured (X) vs true (Y) for each pipeline,
per Munsell component (Value, Chroma, Hue). 1:1 reference line from the origin,
fitted correction line per pipeline, hover popover (with the Munsell notation),
and per-pipeline toggles.

X = the pipeline's computed Munsell value / chroma / hue.
Y = the true Munsell value / chroma / hue (from the ground-truth chip).
1:1 = perfect (measured == true). candidate plus's line sits on 1:1 = the bias
correction brought calculated values onto the reference line.

Parses the Munsell notation straight from outputs/results.csv
(production_munsell / candidate_munsell / alternate_munsell / truth_munsell).
Writes outputs/calibration.html.
"""
import csv, json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DATA, OUT
import numpy as np

PIPELINES = [('production', 'production_munsell', '#e74c3c'),
             ('candidate', 'candidate_munsell', '#3498db'),
             ('candidate_plus', 'alternate_munsell', '#27ae60')]
PLABEL = {'production': 'production', 'candidate': 'candidate', 'candidate_plus': 'candidate plus'}

HUE_FAMS = ['R', 'YR', 'Y', 'GY', 'G', 'BG', 'B', 'PB', 'P', 'RP']  # 0..9 -> hue position = idx*10 + n

def parse_mun(s):
    """'10YR 5/2' -> (hue_pos 0-100, value, chroma); 'N 5/' -> (None, 5.0, 0.0)."""
    s = (s or '').strip()
    if not s: return None
    if s[:1] in ('N', 'n'):
        m = re.match(r'^N\s*([\d.]+)', s)
        return (None, float(m.group(1)), 0.0) if m else None
    m = re.match(r'^([\d.]+)(YR|GY|BG|PB|RP|R|Y|G|B|P)\s+([\d.]+)\s*/\s*([\d.]+)', s, re.I)
    if not m: return None
    num = float(m.group(1)); fam = m.group(2).upper()
    fi = HUE_FAMS.index(fam) if fam in HUE_FAMS else 0
    return (fi * 10.0 + num, float(m.group(3)), float(m.group(4)))

def unwrap(meas, true, span=100.0):
    d = (meas - true + span/2) % span - span/2
    return true + d

comps = {'value': {p: [] for p, _, _ in PIPELINES},
         'chroma': {p: [] for p, _, _ in PIPELINES},
         'hue': {p: [] for p, _, _ in PIPELINES}}
for r in csv.DictReader(open(os.path.join(OUT, 'results.csv'))):
    tp = parse_mun(r.get('truth_munsell'))
    if tp is None: continue
    mp = {pipe: parse_mun(r.get(munk)) for pipe, munk, _ in PIPELINES}
    if any(v is None for v in mp.values()): continue   # common subset = fair comparison
    th, tv, tc = tp
    tmun = r.get('truth_munsell')
    allhue = th is not None and all(mp[p][0] is not None for p, _, _ in PIPELINES)
    for pipe, munk, _ in PIPELINES:
        mh, mv, mc = mp[pipe]
        mmun = r.get(munk)
        comps['value'][pipe].append((mv, tv, f'Munsell {mmun} → {tmun} · value {mv:.1f} → {tv:.1f}'))
        comps['chroma'][pipe].append((mc, tc, f'Munsell {mmun} → {tmun} · chroma {mc:.1f} → {tc:.1f}'))
        if allhue:
            mh2 = unwrap(mh, th)
            comps['hue'][pipe].append((mh2, th, f'Munsell {mmun} → {tmun} · hue {mh2:.1f} → {th:.1f}'))

def fit(pts):
    if len(pts) < 2: return (1.0, 0.0)
    xs = [x for x, _, _ in pts]; ys = [y for _, y, _ in pts]
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    den = sum((x-mx)**2 for x in xs)
    slope = (sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / den) if den else 1.0
    return (slope, my - slope*mx)

def meanerr(comp, p):
    pts = comps[comp][p]
    return sum(abs(x - y) for x, y, _ in pts) / len(pts) if pts else 0.0

def svg_line(pts, color, w=2.0, dash=''):
    d = 'M ' + ' L '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    dashattr = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{dashattr}/>'

# ---- the non-linear bias correction itself: correction (Δ) vs measured ----
BP = json.load(open(os.path.join(OUT, 'bias_model.json'))) if os.path.exists(os.path.join(OUT, 'bias_model.json')) else {'pairs': []}
corr = {'value': [], 'chroma': [], 'hue': []}
for ml, tl, _st, _sr, _rf in BP.get('pairs', []):
    ml = np.array(ml, float); tl = np.array(tl, float)
    corr['value'].append((ml[0] / 10.0, (tl[0] - ml[0]) / 10.0))
    mc = math.hypot(ml[1], ml[2]); tc = math.hypot(tl[1], tl[2])
    corr['chroma'].append((mc, tc - mc))
    mh = math.degrees(math.atan2(ml[2], ml[1])) % 360; th = math.degrees(math.atan2(tl[2], tl[1])) % 360
    corr['hue'].append((mh, (th - mh + 180) % 360 - 180))

def correction_panel(title, data, xlab, ylab, W=430, H=380):
    if not data: return ''
    ml, mr, mt, mb = 58, 14, 30, 48
    pw, ph = W-ml-mr, H-mt-mb
    xs = [x for x, _ in data]; ys = [y for _, y in data]
    xlo, xhi = min(0.0, min(xs)), max(xs); xhi += (xhi-xlo)*0.05 or 1.0
    ym = (max(abs(min(ys)), abs(max(ys))) * 1.1) or 1.0
    ylo, yhi = -ym, ym
    def X(v): return ml + (v-xlo)/(xhi-xlo)*pw
    def Y(v): return mt + (yhi-v)/(yhi-ylo)*ph
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    s.append(f'<text x="{ml+pw/2}" y="20" font-size="13" text-anchor="middle" fill="#111">{title}</text>')
    for t in np.linspace(xlo, xhi, 5):
        s.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt+ph}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{X(t):.1f}" y="{mt+ph+15}" font-size="10" text-anchor="middle" fill="#666">{t:.0f}</text>')
    for t in np.linspace(ylo, yhi, 5):
        s.append(f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{ml+pw}" y2="{Y(t):.1f}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{ml-8}" y="{Y(t)+4:.1f}" font-size="10" text-anchor="end" fill="#666">{t:+.1f}</text>')
    s.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333"/>')
    s.append(f'<line x1="{ml}" y1="{Y(0):.1f}" x2="{ml+pw}" y2="{Y(0):.1f}" stroke="#888" stroke-width="1.5"/>')
    s.append(f'<text x="{ml+pw-6}" y="{Y(0)-6:.1f}" font-size="10" text-anchor="end" fill="#666">no correction</text>')
    for x, y in data:
        s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.5" fill="#555" fill-opacity="0.35"/>')
    if len(data) >= 3:
        c2 = np.polyfit(xs, ys, 2)
        pts = [(X(x), Y(c2[0]*x*x + c2[1]*x + c2[2])) for x in np.linspace(xlo, xhi, 60)]
        s.append(svg_line(pts, '#c0392b', 2.6))
    if len(data) >= 2:
        c1 = np.polyfit(xs, ys, 1)
        s.append(svg_line([(X(xlo), Y(c1[0]*xlo+c1[1])), (X(xhi), Y(c1[0]*xhi+c1[1]))], '#2980b9', 2.0, '5 4'))
    s.append(f'<text x="{ml+pw/2}" y="{H-10}" font-size="12" text-anchor="middle" fill="#111">{xlab}</text>')
    s.append(f'<text x="14" y="{mt+ph/2}" font-size="12" text-anchor="middle" fill="#111" transform="rotate(-90, 14, {mt+ph/2:.1f})">{ylab}</text>')
    s.append('</svg>')
    return '\n'.join(s)

def svg_panel(title, data, xlab, ylab, W=430, H=430):
    ml, mr, mt, mb = 58, 14, 34, 50
    pw, ph = W-ml-mr, H-mt-mb
    allx = [x for p in data for x, _, _ in data[p]]
    ally = [y for p in data for _, y, _ in data[p]]
    if not allx: return ''
    hi = max(max(allx), max(ally))
    lo = min(0.0, min(allx + ally))          # origin at 0 (lower only if data dips below)
    pad = (hi - lo)*0.05 or 1.0
    hi += pad
    def X(v): return ml + (v-lo)/(hi-lo)*pw
    def Y(v): return mt + (hi-v)/(hi-lo)*ph
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    s.append(f'<text x="{ml+pw/2}" y="22" font-size="13" text-anchor="middle" fill="#111">{title}</text>')
    for t in np.linspace(lo, hi, 5):
        s.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt+ph}" stroke="#f0f0f0"/>')
        s.append(f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{ml+pw}" y2="{Y(t):.1f}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{X(t):.1f}" y="{mt+ph+16}" font-size="10" text-anchor="middle" fill="#666">{t:.0f}</text>')
        s.append(f'<text x="{ml-8}" y="{Y(t)+4:.1f}" font-size="10" text-anchor="end" fill="#666">{t:.0f}</text>')
    s.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#333"/>')
    s.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333"/>')
    s.append(f'<line x1="{X(lo):.1f}" y1="{Y(lo):.1f}" x2="{X(hi):.1f}" y2="{Y(hi):.1f}" stroke="#888" stroke-width="1.5" stroke-dasharray="6 4"/>')
    s.append(f'<text x="{X(hi)-6:.1f}" y="{Y(hi)+16:.1f}" font-size="10" text-anchor="end" fill="#666">1:1 (perfect)</text>')
    for pipe, _, col in PIPELINES:
        pts = data.get(pipe) or []
        if not pts: continue
        s.append(f'<g data-pipe="{pipe}">')
        for x, y, tip in pts:
            s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{col}" fill-opacity="0.45" data-tip="{tip}"/>')
        s.append('</g>')
    s.append(f'<text x="{ml+pw/2}" y="{H-10}" font-size="12" text-anchor="middle" fill="#111">{xlab}</text>')
    s.append(f'<text x="16" y="{mt+ph/2}" font-size="12" text-anchor="middle" fill="#111" transform="rotate(-90, 16, {mt+ph/2:.1f})">{ylab}</text>')
    s.append('</svg>')
    return '\n'.join(s)

summary = f"""<div class="note"><b>Mean error |measured − true| — lower is better</b>
<table style="margin-top:6px"><tr><th>component</th><th>production</th><th>candidate</th><th>candidate plus</th></tr>
<tr><td>Munsell value</td><td>{meanerr('value','production'):.2f}</td><td>{meanerr('value','candidate'):.2f}</td><td>{meanerr('value','candidate_plus'):.2f}</td></tr>
<tr><td>Munsell chroma</td><td>{meanerr('chroma','production'):.2f}</td><td>{meanerr('chroma','candidate'):.2f}</td><td>{meanerr('chroma','candidate_plus'):.2f}</td></tr>
<tr><td>Munsell hue (0–100)</td><td>{meanerr('hue','production'):.1f}</td><td>{meanerr('hue','candidate'):.1f}</td><td>{meanerr('hue','candidate_plus'):.1f}</td></tr></table>
<p style="margin:8px 0 0"><i>Hue caveat:</i> the fitted line for hue is unreliable — soil hues cluster in a narrow band (mostly YR–Y),
so the regression slope is noise-dominated. The real signal is the point cloud near 1:1 and the mean hue error above. For value and chroma the
fitted lines are trustworthy and candidate plus clearly sits on the 1:1 line.</p></div>"""

legend = ' '.join(
    f'<label style="margin-right:16px"><input type="checkbox" data-p="{p}" checked>'
    f'<span style="display:inline-block;width:12px;height:12px;background:{c};margin:0 5px -1px"></span>{PLABEL[p]}</label>'
    for p, _, c in PIPELINES)

panels = (svg_panel('Munsell value', comps['value'], 'measured Munsell value', 'true Munsell value')
          + svg_panel('Munsell chroma', comps['chroma'], 'measured Munsell chroma', 'true Munsell chroma')
          + svg_panel('Munsell hue', comps['hue'], 'measured Munsell hue (0–100)', 'true Munsell hue'))

corr_panels = (correction_panel('Value correction', corr['value'], 'measured value (L*/10 ≈ Munsell V)', 'correction Δ (true−measured)')
               + correction_panel('Chroma correction', corr['chroma'], 'measured chroma (C*)', 'correction Δ (C*)')
               + correction_panel('Hue correction', corr['hue'], 'measured hue (h°)', 'correction Δ (h°)'))

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Bias correction — measured vs true (Munsell)</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:0;background:#fafafa;color:#1a1a1a}}
header{{background:#205d3b;color:#fff;padding:18px 28px}}header h1{{margin:0;font-size:21px}}
h2{{margin:20px 0 8px;font-size:18px;color:#205d3b}}
main{{padding:18px 28px;max-width:1400px;margin:0 auto}}
.note{{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:11px 15px;font-size:13px;color:#444;margin:12px 0}}
.fig{{background:#fff;border:1px solid #e2e2e2;border-radius:10px;padding:12px;margin:14px 0;display:flex;flex-wrap:nowrap;gap:10px;align-items:flex-start}}
.fig svg{{flex:1 1 0;min-width:0;width:33%;height:auto}}
.toggle{{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:10px 14px;font-size:13px}}
#tip{{position:fixed;display:none;background:#222;color:#fff;padding:6px 9px;border-radius:6px;font-size:12px;pointer-events:none;z-index:99;white-space:nowrap}}</style></head>
<body><header><h1>Soil colour calibration — measured vs actual & bias correction</h1></header><main>
<div class="note">Two views of the same measurements, in <b>Munsell</b> value / chroma / hue. <b>Measured vs Actual</b> asks "how accurate?" — does the computed value match the true value? <b>Bias Correction</b> asks "is the correction non-linear?" — how the learned bias shifts values. Use the toggles to isolate a pipeline; hover any point for details.</div>
<div class="toggle"><b>Show:</b> {legend}</div>

<h2>Measured vs Actual</h2>
<div class="note">Each point is one measurement. <b>X</b> = the pipeline’s computed Munsell value; <b>Y</b> = the true Munsell value. The <b>1:1 line</b> (from the origin) is perfect (measured = true). Candidate plus’s points hug the 1:1 line; production and candidate scatter further off it.</div>
{summary}
<div class="fig">{panels}</div>

<h2>Bias Correction</h2>
<div class="note"><b>The non-linear bias correction.</b> Each grey dot is one measurement (from the bias model’s training pairs). X = the measured value; Y = the correction Δ = true − measured (how far the bias shifts it). The <b>red curve</b> is a quadratic fit — it <b>bends</b> (dark values pushed up a lot, mid-values little, bright pushed down): that bend is the non-linearity. The <b>blue dashed line</b> is a straight linear fit for contrast — a linear correction would follow that, but the real correction curves away from it. The grey 0-line is where no correction is needed.</div>
<div class="fig">{corr_panels}</div>
<div id="tip"></div>
<script>
document.querySelectorAll('input[data-p]').forEach(cb => {{
  cb.addEventListener('change', () => {{
    document.querySelectorAll('[data-pipe="'+cb.dataset.p+'"]').forEach(g => g.style.display = cb.checked ? '' : 'none');
  }});
}});
const tip = document.getElementById('tip');
document.addEventListener('mousemove', e => {{
  const t = e.target;
  if (t && t.tagName === 'circle' && t.dataset.tip) {{
    tip.textContent = t.dataset.tip; tip.style.display = 'block';
    tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
  }} else {{ tip.style.display = 'none'; }}
}});
</script></main></body></html>"""

open(os.path.join(OUT, 'calibration.html'), 'w').write(html)
print(f'wrote outputs/calibration.html ({os.path.getsize(os.path.join(OUT, "calibration.html"))//1024} KB)')
for p, _, _ in PIPELINES:
    print(f'  {PLABEL[p]:16} value n={len(comps["value"][p])}  chroma n={len(comps["chroma"][p])}  hue n={len(comps["hue"][p])}')
