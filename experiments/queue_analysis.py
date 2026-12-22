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
Follow-up queue items 2 + 3 (from the existing results):
  (2) Munsell-chip accuracy for the alternate pipeline — exact chip, within-1 value /
      chroma / hue (the soil-science metric) alongside dE00.
  (3) Full distribution & uncertainty — percentiles, worst case, bootstrap CI.
Reads results.csv (alternate_* columns).
"""
import csv, os, re, statistics as st, random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in csv.DictReader(open(os.path.join(OUT, 'results.csv')))]
rows = [r for r in rows if '(cal)' not in (r.get('ref') or '')]

def f(r, k):
    v = r.get(k, '')
    try: return float(v)
    except Exception: return None

def parse_munsell(s):
    s = (s or '').strip()
    if not s: return None
    if s.upper().startswith('N'):
        m = re.match(r'^N\s*([\d.]+)', s)
        return ('N', float(m.group(1)), 0.0) if m else None
    m = re.match(r'^([\d.]+)(R|YR|Y|GY|G|BG|B|PB|RP|P)\s+([\d.]+)\s*/\s*([\d.]+)', s, re.I)
    if m:
        hue = f'{m.group(1)}{m.group(2).upper()}'
        return (hue, float(m.group(3)), float(m.group(4)))
    return None

def hue_close(h1, h2):
    if h1 == h2: return True
    # same family & within one numeric hue step (e.g. 10YR vs 7.5YR)
    fam1 = re.sub(r'^[\d.]+', '', h1); fam2 = re.sub(r'^[\d.]+', '', h2)
    if fam1 != fam2: return False
    try:
        n1 = float(re.match(r'^([\d.]+)', h1).group(1)); n2 = float(re.match(r'^([\d.]+)', h2).group(1))
        return abs(n1 - n2) <= 2.6   # ~one Munsell hue step
    except Exception:
        return False

# ---- (2) chip accuracy: alternate_valid (snapped book chip) vs truth ----
exact = v1 = c1 = h1 = 0; n = 0
off_val = []
for r in rows:
    pred = parse_munsell(r.get('alternate_valid'))
    true = parse_munsell(r.get('truth_munsell'))
    if not pred or not true: continue
    n += 1
    ph, pv, pc = pred; th, tv, tc = true
    if pred == true: exact += 1
    if abs(pv - tv) <= 1: v1 += 1
    if abs(pc - tc) <= 1: c1 += 1
    if hue_close(ph, th): h1 += 1
    off_val.append(pv - tv)

print(f'=== (2) Munsell-chip accuracy — alternate pipeline (n={n} measurements) ===')
print(f'  exact chip (hue+value+chroma) : {100*exact/n:5.1f}%')
print(f'  value within &plusmn;1 step        : {100*v1/n:5.1f}%')
print(f'  chroma within &plusmn;1 step       : {100*c1/n:5.1f}%')
print(f'  hue within one step           : {100*h1/n:5.1f}%')
print(f'  mean value error (signed)     : {st.mean(off_val):+5.2f}  (book steps)')

# ---- (3) distribution & uncertainty of alternate dE00 ----
vals = sorted(x for x in (f(r, 'alternate_rounded_dE00') for r in rows) if x is not None)
def pct(v, p): return v[min(len(v)-1, int(p/100*len(v)))]
print(f'\n=== (3) alternate rounded dE00 distribution (n={len(vals)}) ===')
print(f'  min={vals[0]:.1f}  p25={pct(vals,25):.1f}  median={pct(vals,50):.1f}  mean={st.mean(vals):.2f}  p75={pct(vals,75):.1f}  p90={pct(vals,90):.1f}  p95={pct(vals,95):.1f}  max={vals[-1]:.1f}')
print(f'  under 5: {100*sum(1 for v in vals if v<5)/len(vals):.0f}%   under 8: {100*sum(1 for v in vals if v<8)/len(vals):.0f}%   over 15: {100*sum(1 for v in vals if v>15)/len(vals):.0f}%')
# bootstrap 95% CI on the mean
random.seed(0)
means = []
for _ in range(2000):
    s = [random.choice(vals) for _ in vals]
    means.append(st.mean(s))
means.sort()
print(f'  bootstrap 95% CI on mean: [{means[int(.025*len(means))]:.2f}, {means[int(.975*len(means))]:.2f}]')

# ---- how often is alternate worse than candidate (the 1/3 tail) ----
worse = sum(1 for r in rows if f(r,'alternate_rounded_dE00') is not None and f(r,'candidate_rounded_dE00') is not None and f(r,'alternate_rounded_dE00') > f(r,'candidate_rounded_dE00'))
both = sum(1 for r in rows if f(r,'alternate_rounded_dE00') is not None and f(r,'candidate_rounded_dE00') is not None)
print(f'\n  alternate worse than candidate on {worse}/{both} ({100*worse/both:.0f}%) of comparable rows')
