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
"""Per-(value,chroma) color-bias surface from the Munsell sheets, validated held-out.

Each Munsell-chart square is a KNOWN soil colour (nominal Munsell value/chroma) with a
MEASURED colour from the photo. The signed residual (measured - known, in Lab) is the
pipeline's color BIAS at that colour. We learn the bias as a function of (value, chroma)
and correct new measurements toward the nearest chip's bias — applied before snapping.

Validated held-out: fit the bias surface on half the sheets, measure the dE00 improvement
on the other half (a global-offset baseline is shown for contrast).
"""
import csv, json, os
from collections import defaultdict
import numpy as np
from PIL import Image
from munsell_orient import munsell_orientation
from munsell_chips import map_chips

HERE = os.path.dirname(os.path.abspath(__file__))
C_xy, D65_xy = np.array([0.3101, 0.3162]), np.array([0.3127, 0.3290])
import colour

def rgb_to_lab(rgb):
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0))

def munsell_to_lab(spec):
    s = (spec or '').strip()
    m = re_neutral(s)
    if m:
        V = float(m)
        Y = (1.2219*V - 0.23111*V**2 + 0.23951*V**3 - 0.021009*V**4 + 0.0008404*V**5) / 100.0
        Y = max(1e-4, min(1.0, Y))
        L = 116*Y**(1/3) - 16 if Y > 0.008856 else 903.3*Y
        return np.array([L, 0.0, 0.0])
    XYZ_C = colour.xyY_to_XYZ(colour.munsell_colour_to_xyY(s))
    XYZ_D65 = colour.chromatic_adaptation(XYZ_C, colour.xy_to_XYZ(C_xy), colour.xy_to_XYZ(D65_xy))
    return colour.XYZ_to_Lab(XYZ_D65)

def re_neutral(s):
    import re
    m = re.match(r'^N\s*([\d.]+)\s*/?\d*$', s)
    return m.group(1) if m else None

def dE00(a, b):
    return float(colour.delta_E(np.asarray(a), np.asarray(b), method='CIE 2000'))


def collect_chips():
    ann = json.load(open(os.path.join(DATA, 'annotations.json')))
    man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
    chips = []
    for fn, a in ann.items():
        if 'Munsell 7.5 YR' not in a.get('rois', {}):
            continue
        m = man.get(fn)
        if not m:
            continue
        path = m.get('display_path') or m.get('local_path')
        if not path or not os.path.exists(os.path.join(ROOT, path)):
            continue
        im = Image.open(os.path.join(ROOT, path)).convert('RGB')
        pts = a['rois']['Munsell 7.5 YR']['pts']
        xs = [p['x'] for p in pts]; ys = [p['y'] for p in pts]
        roi = np.asarray(im.crop((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))))
        o = munsell_orientation(roi)
        for ch in map_chips(roi, o):
            # skip near-neutral cells (empty paper / hole) — a real 7.5YR chip is brownish
            r, g, b = ch['rgb']
            if abs(r-g) < 12 and abs(g-b) < 12:
                continue
            try:
                known = munsell_to_lab(ch['spec'])
            except Exception:
                continue
            meas = rgb_to_lab(ch['rgb'])
            chips.append({
                'v': round(float(ch['value']), 1), 'c': int(ch['chroma']), 'spec': ch['spec'],
                'known': known, 'meas': meas,
                'fn': fn, 'light': m.get('lighting', ''), 'dev': m.get('device', ''),
            })
    return chips


def main():
    chips = collect_chips()
    print(f'{len(chips)} chip measurements from the Munsell sheets (empty cells skipped)')
    fns = sorted(set(c['fn'] for c in chips))
    import random
    random.seed(0); random.shuffle(fns)
    train_fn = set(fns[:len(fns)//2]); test_fn = set(fns[len(fns)//2:])
    print(f'held-out split: {len(train_fn)} sheets train / {len(test_fn)} sheets test\n')

    # fit bias(v,c) = mean signed residual per cell on train; global mean as fallback
    train = [c for c in chips if c['fn'] in train_fn]
    test = [c for c in chips if c['fn'] in test_fn]
    cell = defaultdict(list)
    for c in train:
        cell[(c['v'], c['c'])].append(c['meas'] - c['known'])
    bias = {k: np.mean(v, axis=0) for k, v in cell.items()}
    glob = np.mean([c['meas'] - c['known'] for c in train], axis=0) if train else np.zeros(3)
    print(f'global bias (train): dL={glob[0]:+.2f} da={glob[1]:+.2f} db={glob[2]:+.2f}')

    # evaluate on held-out chips
    base = []; corr = []; gcorr = []
    for c in test:
        base.append(dE00(c['meas'], c['known']))
        b = bias.get((c['v'], c['c']), glob)
        corr.append(dE00(c['meas'] - b, c['known']))
        gcorr.append(dE00(c['meas'] - glob, c['known']))
    print(f'\nheld-out chip accuracy (dE00 vs known Munsell):')
    print(f'  uncorrected          : {np.mean(base):.2f}  (n={len(base)})')
    print(f'  global offset        : {np.mean(gcorr):.2f}')
    print(f'  per-(value,chroma)   : {np.mean(corr):.2f}   <-- improvement {np.mean(base)-np.mean(corr):+.2f}')

    print('\nbias surface (mean signed residual dL/da/db at each value x chroma):')
    vals = sorted(set(c['v'] for c in chips), reverse=True)
    chrs = sorted(set(c['c'] for c in chips), reverse=True)
    print(f'{"":10}' + ''.join(f'{"/"+str(c):>12}' for c in chrs))
    for v in vals:
        row = f'{str(v)+"/":10}'
        for c in chrs:
            b = bias.get((v, c))
            row += (f'{b[0]:+5.1f}/{b[2]:+4.1f}'.ljust(12) if b is not None else '-'.ljust(12))
        print(row)
    print('\n(dL = lightness bias: + = measured too light, - = too dark; db = blue-yellow)')


if __name__ == '__main__':
    main()
