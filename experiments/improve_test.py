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
Test the three proposed improvements against the baseline (candidate: drop+mean,
single-card WB). Everything measured as raw dE00 (measured vs truth), same data:
  1. Learned bias correction  (measured Lab -> true Lab, linear, 5-fold CV)
  2. Robust reduction         (drop-both-tails, median)
  3. Multi-reference WB       (fuse grey+WhiBal+paper gains)
Non-SpyderChecker refs (they share the same 'correct' WB so reduction is the
only variable; Spyder uses a different WB path).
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
WB_CARDS = ['Grey Card', 'WhiBal Card', 'Printer paper']   # for multi-ref fusion

def clusters(px, k=5):
    q = Image.fromarray(px.astype('uint8').reshape(1, -1, 3)).quantize(colors=k, method=Image.MEDIANCUT)
    pal = q.getpalette()[:k * 3]
    cols = [tuple(pal[i*3:i*3+3]) for i in range(k)]
    counts = sorted(q.getcolors(), reverse=True)
    return [(cols[idx], cnt) for cnt, idx in counts]

def r_drop_mean(px):     # baseline candidate
    c = clusters(px)
    if len(c) > 1: c = sorted(c, key=lambda x: R.luminance(x[0]))[1:]
    w = np.array([x[1] for x in c], float); rg = np.array([x[0] for x in c], float)
    return tuple(int(round(v)) for v in (rg * w[:, None]).sum(0) / w.sum())
def r_drop_both(px):     # drop darkest AND brightest cluster
    c = clusters(px)
    if len(c) > 2:
        c = sorted(c, key=lambda x: R.luminance(x[0]))[1:-1]
    w = np.array([x[1] for x in c], float); rg = np.array([x[0] for x in c], float)
    return tuple(int(round(v)) for v in (rg * w[:, None]).sum(0) / w.sum())
def r_median(px):        # per-channel median
    return tuple(int(round(v)) for v in np.median(px, axis=0))

REDUCTIONS = [('drop+mean (baseline)', r_drop_mean),
              ('drop-both+mean', r_drop_both),
              ('median', r_median)]

def correct_multi(soil_rgb, ref_rgbs, ideals, weights):
    # fused per-channel WB gain = weighted mean of the per-card gains
    num = np.zeros(3); den = 0.0
    for ref_rgb, ideal, w in zip(ref_rgbs, ideals, weights):
        if ref_rgb is None or ideal is None:
            continue
        gain = R.srgb_to_linear(np.array(ideal, float)) / R.srgb_to_linear(np.array(ref_rgb, float))
        num += w * gain
        den += w
    if den == 0:
        return None
    gain = num / den
    out = R.srgb_to_linear(np.array(soil_rgb, float)) * gain
    return tuple(int(round(v)) for v in R.linear_to_srgb(np.clip(out, 0, 1)))

# ---- gather measured Lab (baseline) + truth Lab + per-card data ----
truth_cache = {}
def tlab(spec):
    if spec not in truth_cache:
        try: truth_cache[spec] = R.munsell_to_lab(spec)
        except Exception: truth_cache[spec] = None
    return truth_cache[spec]

# each item: (soil_rgb_per_red, ref_rgbs_per_card, truth_lab)
items = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'):
        continue
    rois = a.get('rois', {})
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path):
        continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None:
        continue
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois:
            continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None:
            continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0:
            continue
        card_px = {}
        for lbl, rt in REFS.items():
            if rt in rois:
                p = R.extract_pixels_from(img, rois[rt]['pts'])
                if len(p):
                    card_px[lbl] = p
        if not card_px:
            continue
        items.append({'soil_px': soil_px, 'cards': card_px, 'truth': tl})

print(f'data: {len(items)} (soil, truth) measurements')

# ---- helper: measured Lab under (reduction, WB) ----
def measured(rf, mode, item):
    soil_rgb = rf(item['soil_px'])
    if mode == 'single':
        # one row per card (use each card's own WB) -> return list of labs
        out = []
        for lbl, p in item['cards'].items():
            ref_rgb = rf(p)
            ideal = types.get(REFS[lbl], {}).get('ideal')
            if ideal is None:
                continue
            corr = R.correct(soil_rgb, ref_rgb, ideal)
            if corr is not None:
                out.append(R.rgb_to_lab(corr))
        return out
    else:
        # multi-reference fused WB (grey+whibal+paper)
        refs = [c for c in WB_CARDS if c in item['cards']]
        if len(refs) < 1:
            return []
        ref_rgbs = [rf(item['cards'][c]) for c in refs]
        ideals = [types.get(REFS[c], {}).get('ideal') for c in refs]
        weights = [1.0] * len(refs)
        corr = correct_multi(soil_rgb, ref_rgbs, ideals, weights)
        return [R.rgb_to_lab(corr)] if corr is not None else []

def de(lab, tl):
    try:
        return R.deltaE00(lab, tl)
    except Exception:
        return None

# ---- 1/2: reduction variants (single-card WB) ----
print('\n=== 2. Robust reduction (single-card WB, raw dE00) ===')
for name, rf in REDUCTIONS:
    vals = []
    for it in items:
        for lab in measured(rf, 'single', it):
            d = de(lab, it['truth'])
            if d is not None:
                vals.append(d)
    print(f'  {name:22} dE00={st.mean(vals):6.2f}  n={len(vals)}')

# ---- 3: multi-reference WB (baseline reduction) ----
print('\n=== 3. Multi-reference WB (drop+mean reduction, raw dE00) ===')
for mode in ('single', 'multi'):
    vals = []
    for it in items:
        for lab in measured(r_drop_mean, mode, it):
            d = de(lab, it['truth'])
            if d is not None:
                vals.append(d)
    lbl = 'single-card WB (baseline)' if mode == 'single' else 'multi-ref fused WB (grey+whi+paper)'
    print(f'  {lbl:32} dE00={st.mean(vals):6.2f}  n={len(vals)}')

# ---- 1: learned bias correction (5-fold CV on baseline measured->truth) ----
print('\n=== 1. Learned bias correction (linear measuredLab->trueLab, 5-fold CV) ===')
pairs = []
for it in items:
    for lab in measured(r_drop_mean, 'single', it):
        pairs.append((np.array(lab, float), it['truth']))
print(f'  training pairs: {len(pairs)}')
rng = np.random.default_rng(0)
idx = np.arange(len(pairs)); rng.shuffle(idx)
folds = np.array_split(idx, 5)
base_all, corr_all = [], []
for k in range(5):
    test = folds[k]
    train = np.concatenate([folds[i] for i in range(5) if i != k])
    # fit true = W^T [measured;1]
    X = np.array([np.append(pairs[i][0], 1.0) for i in train])
    Y = np.array([pairs[i][1] for i in train])
    W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    for i in test:
        ml, tl = pairs[i]
        before = de(ml, tl)
        x = np.append(ml, 1.0)
        cl = x @ W
        after = de(cl, tl)
        if before is not None:
            base_all.append(before)
        if after is not None:
            corr_all.append(after)
print(f'  before correction: dE00={st.mean(base_all):.2f}  (n={len(base_all)})')
print(f'  after  correction: dE00={st.mean(corr_all):.2f}  (n={len(corr_all)})')
print(f'  improvement: {st.mean(base_all)-st.mean(corr_all):+.2f} dE00 (cross-validated, honest)')
