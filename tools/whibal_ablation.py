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
"""Ablation: WhiBal white-balance with grey+white multi-patch vs grey-only.

Both arms use identical pixels, identical reduction (candidate), identical
downstream path. The ONLY difference is the WB gain: one neutral anchor vs two.

Reported twice:
  * PRE-bias  -- isolates the WB stage alone.
  * POST-bias -- what actually ships: each arm gets its OWN measured->true bias
    model, fitted with photo-grouped 5-fold CV (every measurement from one
    capture lands in the same fold), so the comparison is held-out and fair.

Rows are enumerated from annotations.json (source of truth), not results.csv.

Usage:  .venv/bin/python tools/whibal_ablation.py [n_photos]
"""
import sys, os, csv, json, random
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'whibal_ablation.json')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))              # paths.py
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))  # run_eval.py, mediancut.py
from paths import ROOT, DATA  # noqa
from run_eval import (extract_pixels_from, reduce_candidate, correct, correct_gain_pairs,
                      rgb_to_lab, deltaE00, munsell_to_lab_safe, load_soil_colors,
                      load_srgb_array, decode_raw_srgb, ROI_TYPES, fit_bias, apply_bias,
                      normalize_munsell)

N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 0      # 0 = every WhiBal photo
REF_LABEL = 'WhiBal Card'
types = {t['name']: t for t in json.load(open(ROI_TYPES))}
GREY_IDEAL = types['WhiBal (Gray)']['ideal']
WHITE_IDEAL = types['WhiBal (White)']['ideal']
specs = load_soil_colors()

ann = json.load(open(os.path.join(DATA, 'annotations.json')))
manifest = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}

# ---- per-sample truth (same strict lookup as run_eval) ----
sample_truth = {}
for r in manifest.values():
    sid = (r.get('id') or '').strip()
    if len(sid) == 3 and sid.isdigit():
        sample_truth[sid] = {
            'Dry': (r.get('munsell_spectro_dry', '') or '', r.get('munsell_dry', '') or ''),
            'Wet': (r.get('munsell_spectro_wet', '') or '', r.get('munsell_wet', '') or ''),
        }

photos = sorted(fn for fn, e in ann.items()
                if any(k.startswith('WhiBal (Gray)') for k in (e.get('rois') or {})))
if N_SAMPLE:
    random.seed(7)
    photos = random.sample(photos, min(N_SAMPLE, len(photos)))


def truth_for(sample, state):
    sp, bk = sample_truth.get(sample or '', {}).get(state or '', ('', ''))
    sp = normalize_munsell(sp) if sp and '---' not in sp else ''
    bk = normalize_munsell(bk) if bk and '---' not in bk else ''
    lab = munsell_to_lab_safe(sp)
    if lab is None:
        lab = munsell_to_lab_safe(bk)
    return lab


recs = []          # (photo, arm, meas_lab, truth_lab, state, source)
n_photo = n_skip = 0
for fn in photos:
    e, m = ann.get(fn), manifest.get(fn)
    if not e or not m:
        continue
    path = os.path.join(ROOT, m['local_path'])
    try:
        img = decode_raw_srgb(path) if path.lower().endswith('.dng') else load_srgb_array(path)
    except Exception:
        n_skip += 1
        continue
    if img is None:
        n_skip += 1
        continue
    n_photo += 1
    rois = e.get('rois') or {}
    source = 'raw' if path.lower().endswith('.dng') else 'post'

    def px(key):
        roi = rois.get(key)
        if not isinstance(roi, dict):
            return None
        p = extract_pixels_from(img, roi['pts'])
        return p if len(p) else None

    g = px('WhiBal (Gray)')
    if g is None:
        continue
    g_rgb = reduce_candidate(g)
    w = px('WhiBal (White)')
    w_rgb = reduce_candidate(w) if w is not None else None

    for soil_key, sroi in rois.items():
        if not isinstance(sroi, dict) or sroi.get('role') != 'soil':
            continue
        sample, state = sroi.get('sample'), sroi.get('state')
        tl = truth_for(sample, state)
        if tl is None:
            continue
        s = px(soil_key)
        if s is None:
            continue
        s_rgb = reduce_candidate(s)
        arms = {'grey only': correct(s_rgb, g_rgb, GREY_IDEAL)}
        if w_rgb is not None:
            arms['grey+white'] = correct_gain_pairs(
                s_rgb, [(g_rgb, GREY_IDEAL), (w_rgb, WHITE_IDEAL)])
        for arm, corr_rgb in arms.items():
            if corr_rgb is None:
                continue
            recs.append({'photo': fn, 'arm': arm, 'meas': rgb_to_lab(corr_rgb),
                         'truth': tl, 'state': state or '', 'source': source})

print(f'WhiBal white-balance ablation — {n_photo} photos decoded ({n_skip} skipped), '
      f'{len(recs)} measurements')
print(f'  (candidate reduction, truth = spectro L*a*b* where available)\n')

for arm in ('grey only', 'grey+white'):
    v = [deltaE00(r['meas'], r['truth']) for r in recs if r['arm'] == arm]
    if v:
        print(f'  PRE-bias   {arm:12} n={len(v):4}  mean={np.mean(v):.2f}  '
              f'median={np.median(v):.2f}  p90={np.percentile(v, 90):.2f}')

# ---- POST-bias: per-arm bias model, photo-grouped 5-fold CV ----
uniq = sorted({r['photo'] for r in recs})
fold_of = {fn: k % 5 for k, fn in enumerate(uniq)}
print(f'\n  POST-bias  (per-arm measured->true model, photo-grouped 5-fold CV, held-out):')
post = {}
for arm in ('grey only', 'grey+white'):
    idx = [i for i, r in enumerate(recs) if r['arm'] == arm]
    for fold in range(5):
        te = [i for i in idx if fold_of[recs[i]['photo']] == fold]
        tr = [i for i in idx if fold_of[recs[i]['photo']] != fold]
        if not te or len(tr) < 10:
            continue
        W = fit_bias([(recs[i]['meas'], recs[i]['truth'], recs[i]['state'], recs[i]['source'], REF_LABEL)
                      for i in tr])
        for i in te:
            corr = apply_bias(W, recs[i]['meas'], recs[i]['state'], recs[i]['source'], REF_LABEL)
            post.setdefault(arm, []).append(deltaE00(corr, recs[i]['truth']))
for arm in ('grey only', 'grey+white'):
    v = post.get(arm, [])
    if v:
        print(f'             {arm:12} n={len(v):4}  mean={np.mean(v):.2f}  '
              f'median={np.median(v):.2f}  p90={np.percentile(v, 90):.2f}')

a_pre = [deltaE00(r['meas'], r['truth']) for r in recs if r['arm'] == 'grey only']
b_pre = [deltaE00(r['meas'], r['truth']) for r in recs if r['arm'] == 'grey+white']
if a_pre and b_pre:
    print(f'\n  PRE-bias  grey+white advantage: {np.mean(a_pre) - np.mean(b_pre):+.2f} dE00')
a, b = post.get('grey only', []), post.get('grey+white', [])
if a and b:
    print(f'  POST-bias grey+white advantage: {np.mean(a) - np.mean(b):+.2f} dE00')
print('  (positive = grey+white is better)')

# ---- persist for the report (computed here, never hand-entered) ----
a_pre = [deltaE00(r['meas'], r['truth']) for r in recs if r['arm'] == 'grey only']
b_pre = [deltaE00(r['meas'], r['truth']) for r in recs if r['arm'] == 'grey+white']
a_post, b_post = post.get('grey only', []), post.get('grey+white', [])
payload = {
    'pre_advantage': float(np.mean(a_pre) - np.mean(b_pre)) if a_pre and b_pre else None,
    'post_advantage': float(np.mean(a_post) - np.mean(b_post)) if a_post and b_post else None,
    'n_pre_grey': len(a_pre), 'n_pre_gw': len(b_pre),
    'n_post_grey': len(a_post), 'n_post_gw': len(b_post),
    'n_photos': n_photo,
}
json.dump(payload, open(OUT_JSON, 'w'), indent=1)
print(f'\n  wrote {OUT_JSON}')
