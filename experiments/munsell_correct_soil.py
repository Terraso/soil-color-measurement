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
"""(b) Score the per-(value,chroma) color-bias correction on the actual SOIL ROIs.

The bias surface is fit on the Munsell-sheet chips (known colours). We then apply it to
the soil measurements from results.csv and measure the held-out-style improvement:
does correcting each soil by its colour's bias improve the snapped dE00 vs. the soil's
ground-truth Munsell? Uses the soil's PREDICTED (value,chroma) for the bias lookup (the
realistic in-practice case — we don't know the true colour ahead of time)."""
import csv, json, os
from collections import defaultdict
import numpy as np
import colour
from munsell_bias import collect_chips, munsell_to_lab, rgb_to_lab, dE00

HERE = os.path.dirname(os.path.abspath(__file__))
palette = json.load(open(os.path.join(DATA, 'palette.json')))
PAL = np.array([munsell_to_lab(p['spec']) for p in palette])

def snap_lab(lab):
    q = np.tile(np.asarray(lab, float), (len(PAL), 1))
    d = colour.delta_E(q, PAL, method='CIE 2000')
    return PAL[int(np.argmin(d))]

def rgb(s):
    try:
        p = [float(x) for x in (s or '').split(',')]
        return p if len(p) == 3 else None
    except Exception:
        return None

def parse_m(s):
    import re
    m = re.match(r'^(?:\d+(?:\.\d+)?(?:R|YR|Y|GY|G|BG|B|PB|RP|P)|N)\s*([\d.]+)\s*/\s*([\d.]+)?', (s or '').strip())
    if not m:
        return None
    return round(float(m.group(1)), 1), int(float(m.group(2) or 0))

# fit bias(v,c) from the chips
chips = collect_chips()
cell = defaultdict(list)
for c in chips:
    cell[(c['v'], c['c'])].append(c['meas'] - c['known'])
bias = {k: np.mean(v, axis=0) for k, v in cell.items()}
glob = np.mean([c['meas'] - c['known'] for c in chips], axis=0) if chips else np.zeros(3)

for mode, rgbk, mk in (('production', 'production_rgb', 'production_munsell'),
                        ('candidate', 'candidate_rgb', 'candidate_munsell')):
    rows = list(csv.DictReader(open(os.path.join(OUT, 'results.csv'))))
    base = []; corr = []; gcorr = []
    for r in rows:
        pr = rgb(r.get(rgbk))
        if not pr:
            continue
        plab = rgb_to_lab(pr)
        try:
            tlab = munsell_to_lab(r['truth_munsell'])
        except Exception:
            continue
        pm = parse_m(r.get(mk))
        b = bias.get(pm, glob) if pm else glob
        base.append(dE00(snap_lab(plab), tlab))
        corr.append(dE00(snap_lab(plab - b), tlab))
        gcorr.append(dE00(snap_lab(plab - glob), tlab))
    if base:
        print(f'{mode}: soil dE00 vs truth (n={len(base)})')
        print(f'   uncorrected          : {np.mean(base):.2f}')
        print(f'   global offset        : {np.mean(gcorr):.2f}')
        print(f'   per-(value,chroma)   : {np.mean(corr):.2f}   <-- change {np.mean(base)-np.mean(corr):+.2f}')
        print()
