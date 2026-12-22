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
"""Does same-light reference matching help?

For every photo that has >=2 reference ROIs of the SAME card type but DIFFERENT light
tags (e.g. one WhiBal ROI in sun, one in shade), each soil ROI is white-balanced
against BOTH variants and scored. This is a paired within-photo comparison: same
pixels, same reduction, same truth, only the reference ROI differs.

If a reference in matching light matters, "same light" should beat "different light".

Usage:  .venv/bin/python tools/samelight_ablation.py
"""
import sys, os, csv, json
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samelight.json')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))
from paths import ROOT, DATA  # noqa
from run_eval import (extract_pixels_from, reduce_candidate, correct, rgb_to_lab,
                      deltaE00, munsell_to_lab_safe, load_srgb_array, decode_raw_srgb,
                      normalize_munsell, ROI_TYPES)

types = {t['name']: t for t in json.load(open(ROI_TYPES))}
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
manifest = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}

sample_truth = {}
for r in manifest.values():
    sid = (r.get('id') or '').strip()
    if len(sid) == 3 and sid.isdigit():
        sample_truth[sid] = {
            'Dry': (r.get('munsell_spectro_dry', '') or '', r.get('munsell_dry', '') or ''),
            'Wet': (r.get('munsell_spectro_wet', '') or '', r.get('munsell_wet', '') or ''),
        }


def truth_for(sample, state):
    sp, bk = sample_truth.get(sample or '', {}).get(state or '', ('', ''))
    sp = normalize_munsell(sp) if sp and '---' not in sp else ''
    bk = normalize_munsell(bk) if bk and '---' not in bk else ''
    lab = munsell_to_lab_safe(sp)
    return lab if lab is not None else munsell_to_lab_safe(bk)


# ---- find photos offering a real same-light vs different-light choice ----
todo = []
for fn, e in ann.items():
    rois = e.get('rois') or {}
    by_type = {}
    for k, v in rois.items():
        if not isinstance(v, dict):
            continue
        base = v.get('type') or k.split(' #')[0]
        ideal = types.get(base, {}).get('ideal')
        if ideal is None or v.get('role') == 'soil':
            continue
        by_type.setdefault(base, []).append((k, v))
    for base, variants in by_type.items():
        if len(variants) < 2:
            continue
        lights = {v.get('light') for _, v in variants}
        if len(lights) < 2:
            continue                      # multiple ROIs but all in the same light -> no choice
        todo.append((fn, base, variants))

print(f'photos x card-type offering a same-light vs different-light choice: {len(todo)}')
print(f'  (card types: {sorted({t for _, t, _ in todo})})')

recs = []
n_photos = set()
for fn, base, variants in todo:
    e, m = ann.get(fn), manifest.get(fn)
    if not e or not m:
        continue
    path = os.path.join(ROOT, m['local_path'])
    try:
        img = decode_raw_srgb(path) if path.lower().endswith('.dng') else load_srgb_array(path)
    except Exception:
        continue
    if img is None:
        continue
    n_photos.add(fn)
    rois = e['rois']
    ideal = types[base]['ideal']

    def px(key):
        roi = rois.get(key)
        if not isinstance(roi, dict):
            return None
        p = extract_pixels_from(img, roi['pts'])
        return p if len(p) else None

    for soil_key, sroi in rois.items():
        if not (isinstance(sroi, dict) and sroi.get('role') == 'soil'):
            continue
        tl = truth_for(sroi.get('sample'), sroi.get('state'))
        if tl is None:
            continue
        s = px(soil_key)
        if s is None:
            continue
        s_rgb = reduce_candidate(s)
        sl = sroi.get('light')
        for vk, vv in variants:
            v = px(vk)
            if v is None:
                continue
            corr = correct(s_rgb, reduce_candidate(v), ideal)
            recs.append({'photo': fn, 'soil': soil_key,
                         'match': 'same light' if (vv.get('light') and vv.get('light') == sl)
                                  else ('different light' if vv.get('light') else 'unlabelled'),
                         'de': deltaE00(rgb_to_lab(corr), tl)})

print(f'  photos decoded: {len(n_photos)}, paired measurements: {len(recs)}\n')

print('  same-light reference matching (pre-bias; bias correction is identical for both arms):')
for g in ('same light', 'different light', 'unlabelled'):
    v = [r['de'] for r in recs if r['match'] == g]
    if v:
        print(f'    {g:16} n={len(v):4}  mean={np.mean(v):.2f}  median={np.median(v):.2f}')

a = [r['de'] for r in recs if r['match'] == 'same light']
b = [r['de'] for r in recs if r['match'] == 'different light']
if a and b:
    print(f'\n    same-light advantage: {np.mean(b) - np.mean(a):+.2f} dE00   (positive = same light is better)')
    print(f'    NOTE n={min(len(a), len(b))} is small -- treat as indicative, not conclusive.')

# ---- persist for the report (computed here, never hand-entered) ----
a = [r['de'] for r in recs if r['match'] == 'same light']
b = [r['de'] for r in recs if r['match'] == 'different light']
json.dump({'advantage': float(np.mean(b) - np.mean(a)) if a and b else None,
           'n': min(len(a), len(b)), 'n_same': len(a), 'n_diff': len(b),
           'n_photos': len(n_photos)},
          open(OUT_JSON, 'w'), indent=1)
print(f'\n  wrote {OUT_JSON}')
