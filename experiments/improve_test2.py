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
Follow-up improvements, fair tests:
  A1) Multi-reference WB = WhiBal + printer paper (the realistic user pair),
      compared to each single card on the SAME subset (photos having both).
  B)  Non-linear learned bias correction (quadratic measuredLab->trueLab),
      5-fold CV, vs the linear correction.
Raw dE00 vs truth, candidate (drop+mean) reduction, non-SpyderChecker refs.
"""
import os, csv, json, statistics as st
from collections import defaultdict
import numpy as np
from PIL import Image
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
types = {t['name']: t for t in json.load(open(os.path.join(DATA, 'roi_types.json')))}
REFS = {'Postit': 'Yellow Postit', 'Grey Card': '18% Gray',
        'WhiBal Card': 'WhiBal (Gray)', 'Printer paper': 'Printer paper'}
WHI, PAPER = 'WhiBal Card', 'Printer paper'

def clusters(px, k=5):
    q = Image.fromarray(px.astype('uint8').reshape(1, -1, 3)).quantize(colors=k, method=Image.MEDIANCUT)
    pal = q.getpalette()[:k*3]
    cols = [tuple(pal[i*3:i*3+3]) for i in range(k)]
    counts = sorted(q.getcolors(), reverse=True)
    return [(cols[idx], cnt) for cnt, idx in counts]
def r_drop_mean(px):
    c = clusters(px)
    if len(c) > 1: c = sorted(c, key=lambda x: R.luminance(x[0]))[1:]
    w = np.array([x[1] for x in c], float); rg = np.array([x[0] for x in c], float)
    return tuple(int(round(v)) for v in (rg * w[:, None]).sum(0) / w.sum())

def correct_multi(soil_rgb, ref_rgbs, ideals):
    num = np.zeros(3); den = 0
    for ref_rgb, ideal in zip(ref_rgbs, ideals):
        if ref_rgb is None or ideal is None: continue
        g = R.srgb_to_linear(np.array(ideal, float)) / R.srgb_to_linear(np.array(ref_rgb, float))
        num += g; den += 1
    if den == 0: return None
    out = R.srgb_to_linear(np.array(soil_rgb, float)) * (num / den)
    return tuple(int(round(v)) for v in R.linear_to_srgb(np.clip(out, 0, 1)))

_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = R.munsell_to_lab(s)
        except Exception: _t[s] = None
    return _t[s]

# ---- extract items that have BOTH WhiBal and printer paper ----
items = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None: continue
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0: continue
        cards = {}
        for lbl in (WHI, PAPER):
            rt = REFS[lbl]
            if rt in rois:
                p = R.extract_pixels_from(img, rois[rt]['pts'])
                if len(p): cards[lbl] = p
        if WHI in cards and PAPER in cards:
            items.append({'soil_px': soil_px, 'cards': cards, 'truth': tl})
print(f'A1 subset (photos with BOTH WhiBal + paper): {len(items)} soil measurements')

def de(lab, tl):
    try: return R.deltaE00(lab, tl)
    except Exception: return None

# ---- A1: single vs multi-ref WB on the same subset ----
print('\n=== A1) WhiBal + printer paper multi-reference WB (same subset) ===')
res = {'WhiBal only': [], 'Paper only': [], 'WhiBal+paper fused': []}
for it in items:
    soil_rgb = r_drop_mean(it['soil_px'])
    ideal_w = types.get(REFS[WHI], {}).get('ideal')
    ideal_p = types.get(REFS[PAPER], {}).get('ideal')
    rw = r_drop_mean(it['cards'][WHI]); rp = r_drop_mean(it['cards'][PAPER])
    cw = R.correct(soil_rgb, rw, ideal_w)
    cp = R.correct(soil_rgb, rp, ideal_p)
    cm = correct_multi(soil_rgb, [rw, rp], [ideal_w, ideal_p])
    if cw is not None:
        d = de(R.rgb_to_lab(cw), it['truth'])
        if d is not None: res['WhiBal only'].append(d)
    if cp is not None:
        d = de(R.rgb_to_lab(cp), it['truth'])
        if d is not None: res['Paper only'].append(d)
    if cm is not None:
        d = de(R.rgb_to_lab(cm), it['truth'])
        if d is not None: res['WhiBal+paper fused'].append(d)
for k in ('WhiBal only', 'Paper only', 'WhiBal+paper fused'):
    v = res[k]
    print(f'  {k:20} dE00={st.mean(v):6.2f}  n={len(v)}')

# ---- B: linear vs non-linear learned correction (5-fold CV) ----
print('\n=== B) Learned bias correction: linear vs non-linear (5-fold CV) ===')
# baseline measured labs (single WhiBal, full set)
pairs = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None: continue
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0: continue
        for lbl, rt in REFS.items():
            if rt not in rois: continue
            rp = R.extract_pixels_from(img, rois[rt]['pts'])
            if len(rp) == 0: continue
            ideal = types.get(rt, {}).get('ideal')
            if ideal is None: continue
            corr = R.correct(r_drop_mean(soil_px), r_drop_mean(rp), ideal)
            if corr is None: continue
            ml = R.rgb_to_lab(corr)
            pairs.append((np.array(ml, float), tl))
print(f'  training pairs: {len(pairs)}')

def feats_lin(v):
    return np.append(v, 1.0)
def feats_quad(v):
    L, a, b = v
    return np.array([L, a, b, L*L, a*a, b*b, L*a, L*b, a*b, 1.0])

def run_cv(feat):
    rng = np.random.default_rng(0)
    idx = np.arange(len(pairs)); rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    before, after = [], []
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[i] for i in range(5) if i != k])
        X = np.array([feat(pairs[i][0]) for i in tr])
        Y = np.array([pairs[i][1] for i in tr])
        Wm, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        for i in te:
            ml, tl = pairs[i]
            d0 = de(ml, tl); d1 = de(feat(ml) @ Wm, tl)
            if d0 is not None: before.append(d0)
            if d1 is not None: after.append(d1)
    return st.mean(before), st.mean(after)

b0, a_lin = run_cv(feats_lin)
_, a_quad = run_cv(feats_quad)
print(f'  no correction : dE00={b0:.2f}')
print(f'  linear        : dE00={a_lin:.2f}  ({b0-a_lin:+.2f})')
print(f'  quadratic     : dE00={a_quad:.2f}  ({b0-a_quad:+.2f})')
