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
Per-reference bias correction: is it worth it, and does the data support it?

For each soil measurement corrected through a neutral reference (18% grey card,
WhiBal, printer paper), we get a measured Lab that should map to the true (Munsell) Lab.
1) pair counts per reference (data sufficiency).
2) same-soil cross-reference disagreement: the SAME soil in the SAME photo measured
   through different cards. Lighting cancels, so the spread is pure reference bias.
3) global bias vs per-reference bias, both with photo-grouped 5-fold CV (honest):
   does a per-card measured->true map beat one pooled map on held-out data?
"""
import os, csv, json, statistics as st
from collections import defaultdict
import numpy as np
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))

NEUTRAL = {'WhiBal (Gray)': [182]*3, 'WhiBal (White)': [240]*3, '18% Gray': [118]*3, 'Printer paper': [241]*3}
CARDS = ['18% Gray', 'WhiBal (Gray)', 'Printer paper']   # the three per-ref candidates
_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = np.asarray(R.munsell_to_lab(s), float)
        except Exception: _t[s] = None
    return _t[s]
def lin(c): return R.srgb_to_linear(np.asarray(c, float))
def to_srgb(l): return tuple(int(round(v)) for v in R.linear_to_srgb(np.clip(l, 0, 1)))
def correct_gain(soil, pairs):
    num = np.zeros(3); den = np.zeros(3)
    for meas, ideal in pairs:
        m, i = lin(meas), lin(ideal); num += m*i; den += m*m
    g = np.where(den > 0, num/np.where(den > 0, den, 1), 1.0)
    return to_srgb(lin(soil)*g)

# ---- gather per-(photo,soil,card) measured labs ----
# rec: {fn, soil, card, ml, tl}; group key (fn, soil) for the cross-card spread
recs = []
groups = defaultdict(dict)   # (fn,soil) -> {card: ml}
truth_of = {}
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
        soil_rgb = R.reduce_candidate(sp)
        key = (fn, soil_name); truth_of[key] = tl
        for card in CARDS:
            if card not in refs: continue
            if card == 'WhiBal (Gray)':
                pairs = [(refs[card], 182)]
                if 'WhiBal (White)' in refs: pairs.append((refs['WhiBal (White)'], 240))
            else:
                pairs = [(refs[card], NEUTRAL[card])]
            ml = np.asarray(R.rgb_to_lab(correct_gain(soil_rgb, pairs)), float)
            recs.append({'fn': fn, 'soil': soil_name, 'card': card, 'ml': ml, 'tl': tl})
            groups[key][card] = ml

print(f'{len(recs)} (soil,card) measurements across {len(groups)} soil ROIs\n')

print('=== 1) per-reference data sufficiency ===')
for c in CARDS:
    print(f'  {c:16} pairs={sum(1 for r in recs if r["card"]==c):4d}')

print('\n=== 2) same-soil cross-card disagreement (lighting cancels; = reference bias) ===')
def de(a, b):
    try: return R.deltaE00(a, b)
    except Exception: return None
import itertools
pair_de = defaultdict(list)
for key, d in groups.items():
    for x, y in itertools.combinations(sorted(d), 2):
        v = de(d[x], d[y])
        if v is not None: pair_de[(x, y)].append(v)
for (x, y), v in sorted(pair_de.items(), key=lambda kv: -st.mean(kv[1])):
    print(f'  {x:16} vs {y:16} mean dE00={st.mean(v):5.2f}  max={max(v):5.2f}  n={len(v)}')

print('\n=== 3) global vs per-reference bias (photo-grouped 5-fold CV, held-out dE00) ===')
def fit(pairs):
    X = np.array([np.append(r['ml'], 1.0) for r in pairs]); Y = np.array([r['tl'] for r in pairs])
    W, *_ = np.linalg.lstsq(X, Y, rcond=None); return W
def apply(W, ml): return np.append(ml, 1.0) @ W

fns = sorted(set(r['fn'] for r in recs))
rng = np.random.default_rng(0); rng.shuffle(fns)
fn_fold = {f: k % 5 for k, f in enumerate(fns)}
for scheme in ('no bias', 'global bias', 'per-card bias'):
    held = []
    for k in range(5):
        te = [r for r in recs if fn_fold[r['fn']] == k]
        tr = [r for r in recs if fn_fold[r['fn']] != k]
        if scheme == 'global bias':
            W = fit(tr)
            for r in te:
                d = de(apply(W, r['ml']), r['tl'])
                if d is not None: held.append(d)
        elif scheme == 'per-card bias':
            Wc = {c: fit([r for r in tr if r['card'] == c]) for c in CARDS}
            for r in te:
                d = de(apply(Wc[r['card']], r['ml']), r['tl'])
                if d is not None: held.append(d)
        else:
            for r in te:
                d = de(r['ml'], r['tl'])
                if d is not None: held.append(d)
    print(f'  {scheme:16} held-out dE00 = {st.mean(held):6.2f}   n={len(held)}')
