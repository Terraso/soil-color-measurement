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
a2) 3-point WhiBal white balance (black + grey + white), vs single-grey WB.

On the SAME subset (photos with the full Black+Gray+White WhiBal set), candidate
(drop+mean) reduction, raw dE00 vs truth:
  - grey only (ideal 182)          <- current baseline
  - grey + white gain (2-point)
  - black+grey+white gain (3-point least-squares per-channel gain)
  - black+grey+white affine (3-point least-squares per-channel a*meas+b)
Then each is measured with the learned bias correction on top (5-fold CV, honest).
"""
import os, csv, json, statistics as st
import numpy as np
from PIL import Image
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
types = {t['name']: t for t in json.load(open(os.path.join(DATA, 'roi_types.json')))}

G, B, W = 'WhiBal (Gray)', 'WhiBal (Black)', 'WhiBal (White)'
IDEAL = {n: types[n]['ideal'] for n in (G, B, W)}

_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = R.munsell_to_lab(s)
        except Exception: _t[s] = None
    return _t[s]

# ---- gather soil measurements from photos with the full 3-point set ----
items = []  # {soil_rgb, patches:{name:rgb}, truth}
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    if not all(n in rois for n in (G, B, W)): continue
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None: continue
    patches = {}
    for n in (G, B, W):
        p = R.extract_pixels_from(img, rois[n]['pts'])
        if len(p) == 0: patches = None; break
        patches[n] = R.reduce_candidate(p)
    if not patches: continue
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        sp = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(sp) == 0: continue
        items.append({'soil': R.reduce_candidate(sp), 'patches': patches, 'truth': tl})

print(f'a2 subset (full 3-point WhiBal): {len(items)} soil measurements\n')

def lin(c): return R.srgb_to_linear(np.asarray(c, float))
def to_srgb(l): return tuple(int(round(v)) for v in R.linear_to_srgb(np.clip(l, 0, 1)))

def correct_gain(soil, pairs):
    """least-squares per-channel gain in linear light over the given (meas,ideal) pairs."""
    num = np.zeros(3); den = np.zeros(3)
    for meas, ideal in pairs:
        m, i = lin(meas), lin(ideal); num += m*i; den += m*m
    g = np.where(den > 0, num/np.where(den > 0, den, 1), 1.0)
    return to_srgb(lin(soil)*g)

def correct_affine(soil, pairs):
    """least-squares per-channel ideal=a*meas+b in linear light over the pairs."""
    sl = lin(soil); out = np.zeros(3)
    for c in range(3):
        m = np.array([lin(meas)[c] for meas, _ in pairs])
        i = np.array([lin(ideal)[c] for _, ideal in pairs])
        A = np.vstack([m, np.ones_like(m)]).T
        (a, b), *_ = np.linalg.lstsq(A, i, rcond=None)
        out[c] = a*sl[c] + b
    return to_srgb(out)

def de(lab, tl):
    try: return R.deltaE00(lab, tl)
    except Exception: return None

def pairs_for(it):
    p = it['patches']
    return {
        'grey':        ([(p[G], IDEAL[G])], correct_gain),
        'grey+white':  ([(p[G], IDEAL[G]), (p[W], IDEAL[W])], correct_gain),
        '3pt gain':    ([(p[B], IDEAL[B]), (p[G], IDEAL[G]), (p[W], IDEAL[W])], correct_gain),
        '3pt affine':  ([(p[B], IDEAL[B]), (p[G], IDEAL[G]), (p[W], IDEAL[W])], correct_affine),
    }

# ---- raw WB comparison ----
METHODS = ['grey', 'grey+white', '3pt gain', '3pt affine']
measured = {m: [] for m in METHODS}   # (measured_lab, truth) for bias step
print('=== WB method (raw dE00, candidate drop+mean) ===')
for name in METHODS:
    vals = []
    for it in items:
        prs, fn = pairs_for(it)[name]
        corr = fn(it['soil'], prs)
        lab = R.rgb_to_lab(corr); d = de(lab, it['truth'])
        if d is not None:
            vals.append(d); measured[name].append((np.array(lab, float), it['truth']))
    print(f'  {name:12} dE00={st.mean(vals):6.2f}  n={len(vals)}')

# ---- learned bias correction on top (5-fold CV, honest) ----
def feats(v): return np.append(v, 1.0)
def bias_cv(pairs):
    rng = np.random.default_rng(0); idx = np.arange(len(pairs)); rng.shuffle(idx)
    folds = np.array_split(idx, 5); before, after = [], []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[i] for i in range(5) if i != k])
        X = np.array([feats(pairs[i][0]) for i in tr]); Y = np.array([pairs[i][1] for i in tr])
        Wm, *_ = np.linalg.lstsq(X, Y, rcond=None)
        for i in te:
            ml, tl = pairs[i]
            d0 = de(ml, tl); d1 = de(feats(ml) @ Wm, tl)
            if d0 is not None: before.append(d0)
            if d1 is not None: after.append(d1)
    return st.mean(before), st.mean(after)

print('\n=== + learned bias correction (5-fold CV) ===')
for name in METHODS:
    b0, a0 = bias_cv(measured[name])
    print(f'  {name:12} raw {b0:6.2f} -> bias {a0:6.2f}   ({b0-a0:+.2f})')
