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
Multi-reference WB: which pair of common cards gives the best white balance?

For each realistic card pair, compare on the SAME subset (photos having BOTH cards):
  single A  vs  single B  vs  A+B fused (least-squares per-channel gain over both neutrals).
Candidate (drop+mean) reduction, raw dE00 vs truth; then best combos with learned bias (5-fold CV).

Neutral anchors (ideals from roi_types.json):
  WhiBal grey 182, WhiBal white 240, 18% grey card 118 (150 variant), printer paper 241.
"""
import os, csv, json, statistics as st
import numpy as np
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))

NEUTRAL = {
    'WhiBal (Gray)': [182, 182, 182],
    'WhiBal (White)': [240, 240, 240],
    '18% Gray': [118, 118, 118],
    'Printer paper': [241, 241, 241],
}
_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = R.munsell_to_lab(s)
        except Exception: _t[s] = None
    return _t[s]

# ---- gather: soil reduced + all present neutral refs reduced + truth ----
items = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None: continue
    refs = {}
    for n in NEUTRAL:
        if n in rois:
            p = R.extract_pixels_from(img, rois[n]['pts'])
            if len(p): refs[n] = R.reduce_candidate(p)
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        sp = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(sp) == 0: continue
        items.append({'soil': R.reduce_candidate(sp), 'refs': refs, 'truth': tl})
print(f'gathered {len(items)} soil measurements\n')

def lin(c): return R.srgb_to_linear(np.asarray(c, float))
def to_srgb(l): return tuple(int(round(v)) for v in R.linear_to_srgb(np.clip(l, 0, 1)))
def correct_gain(soil, pairs):
    num = np.zeros(3); den = np.zeros(3)
    for meas, ideal in pairs:
        m, i = lin(meas), lin(ideal); num += m*i; den += m*m
    g = np.where(den > 0, num/np.where(den > 0, den, 1), 1.0)
    return to_srgb(lin(soil)*g)
def de(lab, tl):
    try: return R.deltaE00(lab, tl)
    except Exception: return None

def score(sub, anchor_sets):
    """anchor_sets: list of (label, [(ref_name, ideal), ...]). Returns {label: mean dE00} on sub."""
    out = {}
    for label, anchors in anchor_sets:
        vals = []
        for it in sub:
            pairs = [(it['refs'][n], ideal) for n, ideal in anchors if n in it['refs']]
            if len(pairs) != len(anchors): continue
            d = de(R.rgb_to_lab(correct_gain(it['soil'], pairs)), it['truth'])
            if d is not None: vals.append(d)
        out[label] = (st.mean(vals) if vals else float('nan'), len(vals))
    return out

def bias_cv(pairs):
    def feats(v): return np.append(v, 1.0)
    rng = np.random.default_rng(0); idx = np.arange(len(pairs)); rng.shuffle(idx)
    folds = np.array_split(idx, 5); before, after = [], []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[i] for i in range(5) if i != k])
        X = np.array([feats(pairs[i][0]) for i in tr]); Y = np.array([pairs[i][1] for i in tr])
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        for i in te:
            ml, tl = pairs[i]
            d0 = de(ml, tl); d1 = de(feats(ml) @ W, tl)
            if d0 is not None: before.append(d0)
            if d1 is not None: after.append(d1)
    return st.mean(before), st.mean(after)

# ---- fair same-subset comparisons for each realistic pair ----
PAIRS = [
    ('WhiBal grey + white', 'WhiBal (Gray)', 'WhiBal (White)', [182]*3, [240]*3),
    ('WhiBal grey + paper', 'WhiBal (Gray)', 'Printer paper', [182]*3, [241]*3),
    ('grey card + paper', '18% Gray', 'Printer paper', [118]*3, [241]*3),
    ('grey card(150) + paper', '18% Gray', 'Printer paper', [150]*3, [241]*3),
    ('grey card + WhiBal grey', '18% Gray', 'WhiBal (Gray)', [118]*3, [182]*3),
]
print('=== Multi-ref WB: same-subset comparison (raw dE00, candidate drop+mean) ===')
for label, A, B, ia, ib in PAIRS:
    sub = [it for it in items if A in it['refs'] and B in it['refs']]
    if not sub: continue
    r = score(sub, [(A, [(A, ia)]), (B, [(B, ib)]), (f'{label} FUSED', [(A, ia), (B, ib)])])
    print(f'\n  [{label}]  n={len(sub)}')
    for k, (v, n) in r.items():
        print(f'    {k:28} dE00={v:6.2f}  n={n}')

# ---- best combos + learned bias (5-fold CV) ----
print('\n=== + learned bias correction (5-fold CV) ===')
for label, A, B, ia, ib in PAIRS:
    sub = [it for it in items if A in it['refs'] and B in it['refs']]
    if not sub: continue
    # fused measured labs for bias
    pairs = []
    for it in sub:
        prs = [(it['refs'][n], ideal) for n, ideal in [(A, ia), (B, ib)]]
        pairs.append((np.array(R.rgb_to_lab(correct_gain(it['soil'], prs)), float), it['truth']))
    b0, a0 = bias_cv(pairs)
    print(f'  {label:26} fused raw {b0:6.2f} -> bias {a0:6.2f}   ({b0-a0:+.2f})')
