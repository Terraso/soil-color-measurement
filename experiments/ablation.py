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
Pipeline ablation: isolate the individual elements of the reduction change.
Production = median-cut(5) -> largest cluster (mode) -> centroid.
Candidate  = median-cut(5) -> drop darkest -> weighted mean.
Variants isolate: drop-darkest, mean-vs-mode, and clustering. dE00 = raw
(measured vs truth), non-SpyderChecker references only (they use the same
'correct' WB so the reduction is the only variable).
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
REF_LABEL_TO_TYPE = {'Postit': 'Yellow Postit', 'Grey Card': '18% Gray',
                     'WhiBal Card': 'WhiBal (Gray)', 'Printer paper': 'Printer paper'}
NOT_SPY = set(REF_LABEL_TO_TYPE)   # exclude SpyderChecker (different WB)

def clusters(px, k=5):
    q = Image.fromarray(px.astype('uint8').reshape(1, -1, 3)).quantize(colors=k, method=Image.MEDIANCUT)
    pal = q.getpalette()[:k * 3]
    cols = [tuple(pal[i*3:i*3+3]) for i in range(k)]
    counts = sorted(q.getcolors(), reverse=True)
    return [(cols[idx], cnt) for cnt, idx in counts]

def v_production(px):   # mode (largest cluster) -> centroid
    c = clusters(px); return max(c, key=lambda x: x[1])[0]
def v_candidate(px):    # drop darkest -> weighted mean
    c = clusters(px)
    if len(c) > 1: c = sorted(c, key=lambda x: R.luminance(x[0]))[1:]
    w = np.array([x[1] for x in c], float); rgbs = np.array([x[0] for x in c], float)
    return tuple(int(round(v)) for v in (rgbs * w[:, None]).sum(0) / w.sum())
def v_nodrop_mean(px):  # no drop -> weighted mean
    c = clusters(px)
    w = np.array([x[1] for x in c], float); rgbs = np.array([x[0] for x in c], float)
    return tuple(int(round(v)) for v in (rgbs * w[:, None]).sum(0) / w.sum())
def v_drop_mode(px):    # drop darkest -> mode (largest of rest) -> centroid
    c = clusters(px)
    if len(c) > 1: c = sorted(c, key=lambda x: R.luminance(x[0]))[1:]
    return max(c, key=lambda x: x[1])[0]
def v_plain_mean(px):   # no clustering -> mean
    return tuple(int(round(v)) for v in px.mean(0))

VARIANTS = [
    ('production (mode)', v_production),
    ('candidate (drop+mean)', v_candidate),
    ('no-drop + mean', v_nodrop_mean),
    ('drop + mode', v_drop_mode),
    ('plain mean (no cluster)', v_plain_mean),
]

# load truth Lab cache
_lab_cache = {}
def truth_lab(spec):
    if spec not in _lab_cache:
        try:
            _lab_cache[spec] = R.munsell_to_lab(spec)
        except Exception:
            _lab_cache[spec] = None
    return _lab_cache[spec]

res = defaultdict(list)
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
        tl = truth_lab(truth) if truth else None
        if tl is None:
            continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0:
            continue
        for ref_label, ref_type in REF_LABEL_TO_TYPE.items():
            if ref_type not in rois:
                continue
            ref_px = R.extract_pixels_from(img, rois[ref_type]['pts'])
            if len(ref_px) == 0:
                continue
            ideal = types.get(ref_type, {}).get('ideal')
            if not ideal:
                continue
            for name, fn_red in VARIANTS:
                try:
                    s = fn_red(soil_px); r_ = fn_red(ref_px)
                    corr = R.correct(s, r_, ideal)
                    if corr is None:
                        continue
                    de = R.deltaE00(R.rgb_to_lab(corr), tl)
                    if de is not None:
                        res[name].append(de)
                except Exception:
                    pass

print('=== Reduction ablation (raw dE00 vs truth, non-SpyderChecker refs) ===')
print('   (same data + WB for every variant -> only the reduction differs)\n')
base = st.mean(res['candidate (drop+mean)']) if res['candidate (drop+mean)'] else None
for name, _ in VARIANTS:
    v = res[name]
    if not v:
        continue
    se = st.stdev(v) / (len(v) ** 0.5) if len(v) > 1 else 0
    delta = f'  ({st.mean(v)-base:+.2f} vs candidate)' if base is not None else ''
    print(f'  {name:26} dE00={st.mean(v):6.2f}  n={len(v):5}  +/-{se:.2f}{delta}')
