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
"""Test the WhiBal grey ideal: 168 (current) vs 175 vs 182 (true L*74).
Candidate (drop+mean) reduction, single WhiBal WB, raw dE00 vs truth."""
import os, csv, json, statistics as st
import numpy as np
from PIL import Image
import run_eval as R

HERE = os.path.dirname(os.path.abspath(__file__))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
WHI_RT = 'WhiBal (Gray)'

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

_t = {}
def tlab(s):
    if s not in _t:
        try: _t[s] = R.munsell_to_lab(s)
        except Exception: _t[s] = None
    return _t[s]

items = []
for fn, a in ann.items():
    m = man.get(fn)
    if not m or not m.get('local_path'): continue
    rois = a.get('rois', {})
    if WHI_RT not in rois: continue
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path): continue
    img = R.decode_raw_srgb(path) if path.lower().endswith('.dng') else R.load_srgb_array(path)
    if img is None: continue
    whi_px = R.extract_pixels_from(img, rois[WHI_RT]['pts'])
    if len(whi_px) == 0: continue
    for soil_name, mtkey in (('Dry soil', 'munsell_dry'), ('Wet soil', 'munsell_wet')):
        if soil_name not in rois: continue
        truth = R.normalize_munsell(m.get(mtkey))
        tl = tlab(truth) if truth else None
        if tl is None: continue
        soil_px = R.extract_pixels_from(img, rois[soil_name]['pts'])
        if len(soil_px) == 0: continue
        items.append((soil_px, whi_px, tl))

print(f'WhiBal rows: {len(items)}')
for iv in (168, 175, 182):
    vals = []
    ideal = [iv, iv, iv]
    for soil_px, whi_px, tl in items:
        s = r_drop_mean(soil_px); w = r_drop_mean(whi_px)
        corr = R.correct(s, w, ideal)
        if corr is None: continue
        d = R.deltaE00(R.rgb_to_lab(corr), tl)
        if d is not None: vals.append(d)
    print(f'  WhiBal grey ideal={iv}: dE00={st.mean(vals):.2f}  n={len(vals)}')
