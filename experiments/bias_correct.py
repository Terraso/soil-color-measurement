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
"""Held-out bias-correction prototype.

Fits a per-condition color offset (in Lab) on half the photos and measures the
ΔE00 improvement on the OTHER half (held out by photo, so a photo's multiple
reference measurements never straddle train/test). The correction is applied to
the continuous predicted Lab BEFORE snapping to the nearest valid soil chip —
the same flow the app uses (predict → snap)."""
import csv, json, os, random, re
from collections import defaultdict
import numpy as np
import colour

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- color math (identical to run_eval) --------------------------------
C_xy, D65_xy = np.array([0.3101, 0.3162]), np.array([0.3127, 0.3290])
def rgb_to_lab(rgb):
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0))
def munsell_to_lab(spec):
    s = (spec or '').strip()
    m = re.match(r'^N\s*([\d.]+)\s*/?\d*$', s)
    if m:  # neutral gray: a=b=0, L* from Munsell value via the ASTM D1535 relation
        V = float(m.group(1))
        Y = (1.2219*V - 0.23111*V**2 + 0.23951*V**3 - 0.021009*V**4 + 0.0008404*V**5) / 100.0
        Y = max(1e-4, min(1.0, Y))
        L = 116*Y**(1/3) - 16 if Y > 0.008856 else 903.3*Y
        return np.array([L, 0.0, 0.0])
    XYZ_C = colour.xyY_to_XYZ(colour.munsell_colour_to_xyY(s))
    XYZ_D65 = colour.chromatic_adaptation(XYZ_C, colour.xy_to_XYZ(C_xy), colour.xy_to_XYZ(D65_xy))
    return colour.XYZ_to_Lab(XYZ_D65)
def deltaE00(a, b):
    return float(colour.delta_E(np.asarray(a), np.asarray(b), method='CIE 2000'))

# ---- valid-chip palette (re-snap target) ------------------------------
palette = json.load(open(os.path.join(DATA, 'palette.json')))
PAL_SPECS = [p['spec'] for p in palette]
PAL_LAB = np.array([munsell_to_lab(s) for s in PAL_SPECS])   # (436,3)

def snap_chip(lab):
    """Nearest valid soil chip to a Lab (ΔE00). Returns (spec, chip_lab, dE)."""
    q = np.tile(np.asarray(lab, float), (len(PAL_LAB), 1))
    d = colour.delta_E(q, PAL_LAB, method='CIE 2000')
    i = int(np.argmin(d))
    return PAL_SPECS[i], PAL_LAB[i], float(d[i])

def rgb(s):
    if not s:
        return None
    try:
        p = [float(x) for x in s.split(',')]
        return p if len(p) == 3 else None
    except Exception:
        return None

# ---- build records ----------------------------------------------------
rows = list(csv.DictReader(open(os.path.join(OUT, 'results.csv'))))
recs = []
for r in rows:
    tlab = munsell_to_lab(r['truth_munsell'])
    for mode, rgbk in (('production', 'production_rgb'), ('candidate', 'candidate_rgb')):
        pr = rgb(r.get(rgbk))
        if not pr:
            continue
        recs.append({'fn': r['filename'], 'mode': mode, 'plab': rgb_to_lab(pr), 'tlab': tlab,
                     'ref': r['ref'], 'source': r['source'], 'state': r['state'],
                     'dev': r.get('device', ''), 'light': r.get('lighting', '')})

# ---- split by photo (held out) ---------------------------------------
fns = sorted(set(x['fn'] for x in recs))
random.seed(0); random.shuffle(fns)
train_fn = set(fns[:len(fns) // 2]); test_fn = set(fns[len(fns) // 2:])

def evaluate(mode, segkey, label):
    tr = [x for x in recs if x['mode'] == mode and x['fn'] in train_fn]
    te = [x for x in recs if x['mode'] == mode and x['fn'] in test_fn]
    seg = defaultdict(list)
    for x in tr:
        seg[segkey(x)].append(np.array(x['plab']) - np.array(x['tlab']))
    bias = {k: np.mean(v, axis=0) for k, v in seg.items()}
    gb = np.mean([np.array(x['plab']) - np.array(x['tlab']) for x in tr], axis=0) if tr else np.zeros(3)
    base = []; corr = []; gcorr = []
    for x in te:
        plab = np.array(x['plab']); tlab = np.array(x['tlab'])
        base.append(deltaE00(snap_chip(plab)[1], tlab))
        c = plab - bias.get(segkey(x), gb)
        corr.append(deltaE00(snap_chip(c)[1], tlab))
        gcorr.append(deltaE00(snap_chip(plab - gb)[1], tlab))
    return np.mean(base), np.mean(corr), np.mean(gcorr), len(te), len(bias)

print(f'held-out split: {len(train_fn)} train photos, {len(test_fn)} test photos '
      f'({len(recs)} measurements total)\n')
for mode in ('production', 'candidate'):
    print(f'=== {mode} — held-out test ΔE00 (snapped to nearest chip) ===')
    print(f'   {"correction":22} {"baseline":>9} {"per-seg":>9} {"global":>9}   segs  test-n')
    for label, key in [('no correction (ref)', lambda x: 'ALL'),
                       ('per source+state', lambda x: (x['source'], x['state'])),
                       ('per reference', lambda x: x['ref']),
                       ('per ref+source', lambda x: (x['ref'], x['source'])),
                       ('per ref+src+state', lambda x: (x['ref'], x['source'], x['state']))]:
        b, c, g, nt, ns = evaluate(mode, key, label)
        flag = ' <-- helps' if c < b - 0.01 else (' (overfit?)' if c > b else '')
        print(f'   {label:22} {b:9.2f} {c:9.2f} {g:9.2f}   {ns:3}  {nt:5}{flag}')
    print()

# ---- what photos increase confidence? per-segment train counts -------
print('=== confidence: train n per ref+source+state segment (thin = need more photos) ===')
seg = defaultdict(int)
for x in recs:
    if x['mode'] == 'candidate' and x['fn'] in train_fn:
        seg[(x['ref'], x['source'], x['state'])] += 1
for k in sorted(seg):
    n = seg[k]
    warn = '  <-- LOW, add photos' if n < 15 else ''
    print(f'   {k[0]:14}{k[1]:5}{k[2]:5} train n={n:3}{warn}')
