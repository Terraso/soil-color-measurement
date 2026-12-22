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
Can a NON-LINEAR + CONDITION-AWARE bias correction beat the current global LINEAR one
on the improved pipeline (candidate reduction + best WB)?

Recompute each improved measurement's PRE-bias Lab + truth Lab + condition attributes,
then (photo-grouped 5-fold CV, held-out colour-science dE00):
  none    : measured Lab used as-is (candidate+WB, no correction)
  A linear: global linear measured->true (the current improved correction)
  B nonlin: global quadratic measured->true (targets the value compression)
  C cond  : non-linear + condition offsets (state / source / reference)
Also: is the value compression predictable from the MEASURED value (usable at
prediction time), or only from the true value (irreducible regression-to-mean)?
"""
import os, csv, json, math, statistics as st
from collections import defaultdict
import numpy as np
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
types = {t['name']: t for t in json.load(open(os.path.join(DATA, 'roi_types.json')))}

_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = np.asarray(R.munsell_to_lab(s), float)
        except Exception: _t[s] = None
    return _t[s]

def impr_measure(img, rois, ref_type, soil_px):
    """The improved pipeline's PRE-bias colour for one (soil, reference)."""
    if ref_type == 'SpyderChecker24':
        meas = R.sample_spyder(img, rois[ref_type]['pts'])
        if meas is None: return None
        coef = R.fit_spyder_multivariate(meas)
        return R.reduce_candidate_mean(R.apply_spyder_multivariate(soil_px, coef))
    ideal = types.get(ref_type, {}).get('ideal')
    if ideal is None: return None
    ref_px = R.extract_pixels_from(img, rois[ref_type]['pts'])
    if len(ref_px) == 0: return None
    soil_rgb = R.reduce_candidate(soil_px)
    ref_rgb = R.reduce_candidate(ref_px)
    if ref_type == 'WhiBal (Gray)' and 'WhiBal (White)' in rois:
        wp = R.extract_pixels_from(img, rois['WhiBal (White)']['pts'])
        ipairs = [(ref_rgb, ideal)]
        if len(wp):
            ipairs.append((R.reduce_candidate(wp), types.get('WhiBal (White)', {}).get('ideal')))
        return R.correct_gain_pairs(soil_rgb, ipairs)
    return R.correct(soil_rgb, ref_rgb, ideal)

# ---- collect pre-bias improved measurements ----
recs = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    is_dng = path.lower().endswith('.dng')
    img = R.decode_raw_srgb(path) if is_dng else R.load_srgb_array(path)
    if img is None: continue
    source = 'raw' if is_dng else 'post'
    for soil_name, mtkey, state in (('Dry soil', 'munsell_dry', 'Dry'), ('Wet soil', 'munsell_wet', 'Wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0: continue
        for ref_label, ref_type in R.REF_CARDS.items():
            if ref_type not in rois: continue
            rgb = impr_measure(img, rois, ref_type, soil_px)
            if rgb is None: continue
            recs.append({'fn': fn, 'ml': np.asarray(R.rgb_to_lab(rgb), float), 'tl': tl,
                         'state': state, 'source': source, 'ref': ref_label})
print(f'{len(recs)} improved pre-bias measurements across {len(set(r["fn"] for r in recs))} photos\n')

# ---- diagnostic: is value compression predictable from the MEASURED value? ----
print('=== residual (measured - true) vs MEASURED value (is compression usable at predict time?) ===')
def band(v): return 'V<3' if v < 3 else 'V 3-4.5' if v < 4.5 else 'V 4.5-6' if v < 6 else 'V 6+'
for lo, hi, lbl in [(0, 3, 'V<3'), (3, 4.5, 'V 3-4.5'), (4.5, 6, 'V 4.5-6'), (6, 10, 'V 6+')]:
    sub = [r for r in recs if lo <= r['ml'][0] / 10.0 < hi]
    if not sub: continue
    dL = [r['ml'][0] - r['tl'][0] for r in sub]
    print(f'  measured {lbl:9} n={len(sub):4}  dL={st.mean(dL):+6.2f}')
print('  (a clear trend here = the compression is predictable from the measured value = correctable)')
print('  (flat = it is pure regression-to-mean noise = NOT correctable)\n')

# ---- feature maps ----
def feat_none(v, r): return None
def feat_lin(v, r): return np.array([v[0], v[1], v[2], 1.0])
def feat_quad(v, r):
    L, a, b = v
    return np.array([L, a, b, L*L, a*a, b*b, L*a, L*b, a*b, 1.0])
REFS = ['WhiBal Card', 'Grey Card', 'SpyderChecker', 'Printer paper']  # Postit = base
def feat_cond(v, r):
    base = feat_quad(v, r).tolist()
    cond = [1.0 if r['state'] == 'Dry' else 0.0,
            1.0 if r['source'] == 'raw' else 0.0]
    cond += [1.0 if r['ref'] == x else 0.0 for x in REFS]
    return np.array(base + cond)

def cv(recs, featfn):
    fns = sorted(set(r['fn'] for r in recs))
    rng = np.random.default_rng(0); rng.shuffle(fns)
    fold = {f: k % 5 for k, f in enumerate(fns)}
    held = []
    for k in range(5):
        tr = [r for r in recs if fold[r['fn']] != k]
        te = [r for r in recs if fold[r['fn']] == k]
        if featfn is feat_none:
            for r in te:
                d = R.deltaE00(r['ml'], r['tl'])
                if d is not None: held.append(d)
            continue
        X = np.array([featfn(r['ml'], r) for r in tr]); Y = np.array([r['tl'] for r in tr])
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        for r in te:
            pred = featfn(r['ml'], r) @ W
            d = R.deltaE00(pred, r['tl'])
            if d is not None: held.append(d)
    return st.mean(held), len(held)

print('=== held-out dE00 (photo-grouped 5-fold CV, colour-science) ===')
base, _ = cv(recs, feat_none)
print(f'  none (no correction)        : {base:6.2f}')
for name, fn in [('A linear global (current)', feat_lin),
                 ('B non-linear global       ', feat_quad),
                 ('C non-linear + condition  ', feat_cond)]:
    m, n = cv(recs, fn)
    print(f'  {name}: {m:6.2f}   recovery vs A-line shown below')
# recovery vs the current linear
a_only, _ = cv(recs, feat_lin)
for name, fn in [('B non-linear', feat_quad), ('C non-linear+cond', feat_cond)]:
    m, _ = cv(recs, fn)
    print(f'  -> {name}: {a_only - m:+.2f} dE00 vs current linear')
