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
Remaining bias after the improved pipeline (candidate reduction + best WB + global bias).

Analyze the SIGNED residual (predicted Lab - true Lab) of the improved output, decomposed
into Munsell value / chroma / hue, and broken down by condition. A condition that shows a
consistent signed residual is a candidate for a further correction; random scatter is not.
Uses results.csv (improved_rgb is the CV/held-out corrected value). colour-science Lab.
"""
import csv, math, os, statistics as st
from collections import defaultdict
import numpy as np
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in csv.DictReader(open(os.path.join(OUT, 'results.csv')))]

_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = np.asarray(R.munsell_to_lab(s), float)
        except Exception: _t[s] = None
    return _t[s]

def parse_rgb(s):
    try: return [int(x) for x in s.split(',')]
    except Exception: return None

def vch(lab):
    L, a, b = lab
    return L, math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360.0

# ---- signed residuals for the improved pipeline ----
recs = []
for r in rows:
    if r.get('improved_rgb') in (None, ''):
        continue
    rgb = parse_rgb(r['improved_rgb'])
    tl = tlab(r.get('truth_munsell'))
    if rgb is None or tl is None:
        continue
    pl = np.asarray(R.rgb_to_lab(rgb), float)
    dL, da, db = (pl - tl)
    _, pC, pH = vch(pl); tV, tC, tH = vch(tl)
    dH = ((pH - tH + 180) % 360) - 180
    recs.append({
        'dL': dL, 'da': da, 'db': db,
        'dV': dL / 10.0, 'dC': pC - tC, 'dH': dH,
        'tV': tV / 10.0, 'tC': tC,
        'state': r.get('state'), 'lighting': r.get('lighting'), 'source': r.get('source'),
        'ref': r.get('ref'), 'device': r.get('device'), 'angle': r.get('angle'),
    })
print(f'{len(recs)} improved measurements with a valid truth\n')

def summarize(label, items):
    if not items:
        return
    dV = [x['dV'] for x in items]; dC = [x['dC'] for x in items]
    dL = [x['dL'] for x in items]; da = [x['da'] for x in items]; db = [x['db'] for x in items]
    dH = [x['dH'] for x in items if x['tC'] > 5]
    def m(a): return f'{st.mean(a):+6.2f}' if a else '   n/a'
    print(f'  {label:22} n={len(items):4}  dValue={m(dV)}  dChroma={m(dC)}  '
          f'dL={m(dL)}  da={m(da)}  db={m(db)}  dHue={m(dH)}')

print('=== GLOBAL remaining bias (should be ~0 if global correction worked) ===')
summarize('ALL', recs)

print('\n=== By soil state ===')
for g in ['Dry', 'Wet']:
    summarize(g, [x for x in recs if x['state'] == g])
print('\n=== By lighting ===')
for g in ['Sunny', 'Cloudy', 'Inside']:
    summarize(g, [x for x in recs if x['lighting'] == g])
print('\n=== By source ===')
for g in ['raw', 'post']:
    summarize(g, [x for x in recs if x['source'] == g])
print('\n=== By reference ===')
for g in ['WhiBal Card', 'Printer paper', 'Grey Card', 'Postit', 'SpyderChecker']:
    summarize(g, [x for x in recs if x['ref'] == g])
print('\n=== By true value band (non-linearity check) ===')
for lo, hi, lbl in [(0, 3, 'dark V<3'), (3, 4.5, 'V 3-4.5'), (4.5, 6, 'V 4.5-6'), (6, 10, 'V 6+')]:
    summarize(lbl, [x for x in recs if lo <= x['tV'] < hi])
print('\n=== By true chroma band (non-linearity check) ===')
for lo, hi, lbl in [(0, 2, 'C<2 (grey)'), (2, 4, 'C 2-4'), (4, 6, 'C 4-6'), (6, 99, 'C 6+')]:
    summarize(lbl, [x for x in recs if lo <= x['tC'] < hi])

def band(a):
    try: a = float(a)
    except (TypeError, ValueError): return '(no angle)'
    return '0-14' if a < 14 else '14-25' if a < 25 else '25-40' if a < 40 else '40+'
print('\n=== By sun elevation ===')
for g in ['0-14', '14-25', '25-40', '40+', '(no angle)']:
    summarize(g, [x for x in recs if band(x['angle']) == g])
