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
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA, OUT, ROOT  # noqa
#!/usr/bin/env python3
"""
Visualize the learned bias correction (measured Lab -> true Lab).

The map is non-linear in (L,a,b) and condition-aware (state / source / ref).
This draws:
  1. Value shift  dL vs L*   -- the non-linear, value-dependent correction.
  2. Chroma shift dC vs C    -- the saturation fix.
  3. A Lab "cylinder" (L* vertical, a*b* cross-section) with shift vectors.
  4. a*b* vector field at a low and a high L* slice.
Reads bias_model.json (W + REF_COND + a sample of measured->true pairs).
Output: bias_viz.html (self-contained SVG).
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = json.load(open(os.path.join(OUT, 'bias_model.json')))
W = np.asarray(M['W'], float)          # (nfeat, 3)
REF_COND = M['REF_COND']
PAIRS = M.get('pairs', [])

def feat(v, state, source, ref):
    L, a, b = v
    base = [L, a, b, L*L, a*a, b*b, L*a, L*b, a*b, 1.0]
    cond = [1.0 if state == 'Dry' else 0.0, 1.0 if source == 'raw' else 0.0]
    cond += [1.0 if ref == x else 0.0 for x in REF_COND]
    return np.array(base + cond)

def bias(v, state='Dry', source='post', ref='WhiBal Card'):
    return feat(v, state, source, ref) @ W   # -> true Lab

# representative condition for the curves
CONDC = ('Dry', 'post', 'WhiBal Card')

# ---------------------------------------------------------------- small SVG helpers
def svg_line(pts, color, w=2.0, dash=''):
    d = 'M ' + ' L '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    dashattr = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{dashattr}/>'

def axis(x0, y0, x1, y1):
    return f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="#333" stroke-width="1"/>'

def text(x, y, s, size=11, anchor='middle', color='#111'):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{s}</text>'

# ---------------------------------------------------------------- 1. value shift dL vs L*
def graph_value_shift():
    W_, H_ = 560, 340
    ml, mr, mt, mb = 60, 20, 30, 45
    pw, ph = W_-ml-mr, H_-mt-mb
    def X(L): return ml + (L/100.0)*pw
    lo, hi = -14, 14
    def Y(d): return mt + (hi-d)/(hi-lo)*ph
    s = [f'<svg width="{W_}" height="{H_}" xmlns="http://www.w3.org/2000/svg">']
    s.append(text(ml+pw/2, 20, 'Value (L*) shift vs L*  —  the non-linear, value-dependent correction', 13, 'middle'))
    # grid
    for d in range(-12, 13, 4):
        s.append(f'<line x1="{ml}" y1="{Y(d):.1f}" x2="{ml+pw}" y2="{Y(d):.1f}" stroke="#eee"/>')
        s.append(text(ml-8, Y(d)+4, f'{d:+d}', 10, 'end'))
    s.append(axis(ml, Y(0), ml+pw, Y(0)))
    for L in range(0, 101, 20):
        s.append(f'<line x1="{X(L):.1f}" y1="{mt}" x2="{X(L):.1f}" y2="{mt+ph}" stroke="#f2f2f2"/>')
        s.append(text(X(L), mt+ph+16, f'{L}', 10))
    s.append(text(ml+pw/2, H_-8, 'measured L*', 11))
    s.append(text(18, mt+ph/2, 'ΔL* (true − measured)', 11, 'middle'))
    curves = [('neutral soil (a=b=0)', 0, 0, '#1f77b4', ''),
              ('typical soil (a=5,b=15)', 5, 15, '#d62728', ''),
              ('typical soil, RAW', 5, 15, '#d62728', '4 3')]
    for name, a, b, col, dash in curves:
        st, src, rf = CONDC
        if dash:
            src = 'raw'
        pts = []
        for L in range(0, 101, 2):
            out = bias((L, a, b), st, src, rf)
            pts.append((X(L), Y(out[0]-L)))
        s.append(svg_line(pts, col, 2.2, dash))
    # legend
    ly = mt+12
    for name, a, b, col, dash in curves:
        s.append(svg_line([(ml+pw-230, ly), (ml+pw-190, ly)], col, 2.2, dash))
        s.append(text(ml+pw-185, ly+4, name, 10, 'start'))
        ly += 18
    s.append('</svg>')
    return '\n'.join(s)

# ---------------------------------------------------------------- 2. chroma shift dC vs C
def graph_chroma_shift():
    W_, H_ = 560, 320
    ml, mr, mt, mb = 60, 20, 30, 45
    pw, ph = W_-ml-mr, H_-mt-mb
    def X(C): return ml + (C/25.0)*pw
    lo, hi = -6, 3
    def Y(d): return mt + (hi-d)/(hi-lo)*ph
    s = [f'<svg width="{W_}" height="{H_}" xmlns="http://www.w3.org/2000/svg">']
    s.append(text(ml+pw/2, 20, 'Chroma (C) shift vs chroma  —  the saturation fix', 13, 'middle'))
    for d in range(-6, 4, 2):
        s.append(f'<line x1="{ml}" y1="{Y(d):.1f}" x2="{ml+pw}" y2="{Y(d):.1f}" stroke="#eee"/>')
        s.append(text(ml-8, Y(d)+4, f'{d:+d}', 10, 'end'))
    s.append(axis(ml, Y(0), ml+pw, Y(0)))
    for C in range(0, 26, 5):
        s.append(text(X(C), mt+ph+16, f'{C}', 10))
    s.append(text(ml+pw/2, H_-8, 'measured chroma C* = √(a*²+b*²)', 11))
    s.append(text(18, mt+ph/2, 'ΔC* (true − measured)', 11, 'middle'))
    st, src, rf = CONDC
    for L, col in ((35, '#2ca02c'), (55, '#1f77b4'), (75, '#9467bd')):
        pts = []
        for C in range(0, 25):
            h = math.radians(55)   # a typical soil hue (yellows)
            out = bias((L, C*math.cos(h), C*math.sin(h)), st, src, rf)
            C2 = math.hypot(out[1], out[2]); pts.append((X(C), Y(C2-C)))
        s.append(svg_line(pts, col, 2.2))
        s.append(text(ml+pw-120, Y((bias((L,22*math.cos(math.radians(55)),22*math.sin(math.radians(55))),st,src,rf)[1]**2+bias((L,22*math.cos(math.radians(55)),22*math.sin(math.radians(55))),st,src,rf)[2]**2)**.5-22)+4, f'L*={L}', 10, 'start'))
    s.append('</svg>')
    return '\n'.join(s)

# ---------------------------------------------------------------- 3. Lab cylinder with shift vectors
def graph_cylinder():
    W_, H_ = 620, 520
    cx, cy = W_/2, 420
    scale = 7.0        # px per chroma unit (a,b)
    zscale = 3.6       # px per L* unit
    theta = math.radians(32)   # azimuth
    tilt = 0.42                # depth->vertical foreshortening
    def P(a, b, L):
        u = a*math.cos(theta) - b*math.sin(theta)
        v = a*math.sin(theta) + b*math.cos(theta)
        return (cx + u*scale, cy - L*zscale + v*scale*tilt)
    s = [f'<svg width="{W_}" height="{H_}" xmlns="http://www.w3.org/2000/svg">']
    s.append(text(cx, 22, 'Lab cylinder  —  L* vertical, a*b* cross-section; arrows = bias shift (measured → true)', 13, 'middle'))
    s.append(text(cx, 40, 'arrow length amplified 4× so the shift is visible', 10, 'middle', '#666'))
    # cylinder shell: top (L=100) and bottom (L=0) rings
    for L, col in ((0, '#bbb'), (100, '#bbb')):
        ring = [P(24*math.cos(math.radians(h)), 24*math.sin(math.radians(h)), L) for h in range(0, 361, 10)]
        s.append(svg_line(ring, col, 1.2))
    # vertical guide lines
    for h in range(0, 360, 45):
        x0, y0 = P(24*math.cos(math.radians(h)), 24*math.sin(math.radians(h)), 0)
        x1, y1 = P(24*math.cos(math.radians(h)), 24*math.sin(math.radians(h)), 100)
        s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#ddd"/>')
    # L* ticks
    for L in (0, 25, 50, 75, 100):
        x, y = P(0, 0, L)
        s.append(text(x-2, y, f'L*{L}', 9, 'end', '#888'))
    # shift vectors on a grid (L, chroma, hue)
    AMP = 4.0
    st, src, rf = CONDC
    n = 0
    for L in (15, 35, 55, 75, 92):
        for C in (8, 16, 22):
            for hdeg in (20, 90, 160, 250):
                h = math.radians(hdeg)
                a, b = C*math.cos(h), C*math.sin(h)
                out = bias((L, a, b), st, src, rf)
                x0, y0 = P(a, b, L)
                da, db, dL = (out[0]-L), out[1]-a, out[2]-b
                x1, y1 = P(a+da*AMP, b+db*AMP, L+dL*AMP)
                # color by |shift|
                mag = math.sqrt(da*da+db*db+dL*dL)
                col = '#c0392b' if mag > 6 else '#e67e22' if mag > 3 else '#2980b9'
                s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="1.6" marker-end="url(#ah)"/>')
                n += 1
    s.append('<defs><marker id="ah" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="#555"/></marker></defs>')
    s.append('</svg>')
    return '\n'.join(s)

# ---------------------------------------------------------------- 4. a*b* vector field (two L* slices)
def graph_ab_field():
    W_, H_ = 620, 320
    panels = [(35, 'low L* (dark soil)'), (75, 'high L* (light soil)')]
    s = [f'<svg width="{W_}" height="{H_}" xmlns="http://www.w3.org/2000/svg">']
    s.append(text(W_/2, 20, 'a*b* shift field (chroma/hue) at a low and high L* slice — arrows amplified 4×', 13, 'middle'))
    st, src, rf = CONDC
    AMP = 4.0
    for pi, (L, label) in enumerate(panels):
        cx = 170 + pi*300
        cy = 175
        sc = 5.2
        # crosshair + circle
        s.append(f'<line x1="{cx-24*sc:.0f}" y1="{cy}" x2="{cx+24*sc:.0f}" y2="{cy}" stroke="#ddd"/>')
        s.append(f'<line x1="{cx}" y1="{cy-24*sc:.0f}" x2="{cx}" y2="{cy+24*sc:.0f}" stroke="#ddd"/>')
        s.append(f'<circle cx="{cx}" cy="{cy}" r="{18*sc:.0f}" fill="none" stroke="#ccc"/>')
        s.append(text(cx, cy+24*sc+22, label, 11, 'middle'))
        s.append(text(cx+24*sc+4, cy+4, '+a*', 10, 'start', '#999'))
        s.append(text(cx+4, cy-24*sc-4, '+b*', 10, 'start', '#999'))
        for C in (6, 12, 18):
            for hdeg in range(0, 360, 30):
                h = math.radians(hdeg)
                a, b = C*math.cos(h), C*math.sin(h)
                out = bias((L, a, b), st, src, rf)
                x0, y0 = cx+a*sc, cy-b*sc
                x1, y1 = cx+(a+(out[1]-a)*AMP)*sc, cy-(b+(out[2]-b)*AMP)*sc
                mag = math.hypot(out[1]-a, out[2]-b)
                col = '#c0392b' if mag > 4 else '#e67e22' if mag > 2 else '#2980b9'
                s.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="1.5" marker-end="url(#ah)"/>')
    s.append('</svg>')
    return '\n'.join(s)

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Bias correction visualization</title>
<style>body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:0;background:#fafafa;color:#1a1a1a}}
header{{background:#205d3b;color:#fff;padding:20px 28px}}header h1{{margin:0;font-size:22px}}
main{{padding:20px 28px;max-width:700px;margin:0 auto}}
.note{{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:12px 16px;font-size:13px;color:#444;margin:14px 0}}
.fig{{background:#fff;border:1px solid #e2e2e2;border-radius:10px;padding:14px;margin:16px 0}}</style></head>
<body><header><h1>Bias correction — measured L*a*b* → true L*a*b*</h1></header><main>
<div class="note">The learned bias map is <b>non-linear in L*, a*, b*</b> and <b>condition-aware</b> (soil state, RAW/POST, reference card).
Below: how much it shifts a colour, as a function of where the colour sits in L*a*b* space. Shown for a representative condition
(dry soil, POST, WhiBal). Arrow length is amplified so small shifts are visible.</div>
<div class="fig">{graph_value_shift()}</div>
<div class="note">The <b>ΔL* vs L*</b> curve is the "value-dependent" part: it doesn't shift every colour by the same amount — dark and light
colours are pulled toward the middle (mid-tones barely move). That&rsquo;s partly a real bias correction and partly regression-to-the-mean (extreme
measurements are partly noise). The far ends are also where we have the least data, so treat them as extrapolation.</div>
<div class="fig">{graph_chroma_shift()}</div>
<div class="fig">{graph_cylinder()}</div>
<div class="fig">{graph_ab_field()}</div>
<div class="note">On the cylinder and a*b* fields, arrows show how the map shifts a colour in Lab: <b>value</b> (up/down along L*) and <b>chroma/hue</b>
(toward a moderate chroma &mdash; low-chroma colours pushed out, high-chroma pulled in). The condition-aware part offsets the whole map per card / soil-state / RAW-vs-POST.</div>
</main></body></html>"""

open(os.path.join(OUT, 'bias_viz.html'), 'w').write(html)
print(f'wrote bias_viz.html ({os.path.getsize(os.path.join(OUT, "bias_viz.html"))//1024} KB)')
