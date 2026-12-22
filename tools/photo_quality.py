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
Capture-quality signals -> "what makes a photo bad".

Computes quality signals that are measurable WITHOUT knowing the true soil colour
(so they can gate / down-weight the bias correction without circularity):
  - soil_clip  : fraction of soil ROI pixels hard-clipped (blown highlights) — colour lost
  - soil_lum   : mean soil-ROI luminance (very dark / very bright = harder)
  - blur       : Laplacian variance of the soil ROI / full frame (low = out of focus)
  - frame_clip : fraction of the WHOLE frame clipped (over-exposed scene)

Joins them to results.csv (per measurement) and ranks each trait by how much worse
the pipeline reads on those photos (outcome = candidate raw dE00, i.e. how far the
pre-bias read is from truth). This produces an evidence-backed "bad picture" list for
(a) the bias-correction quality gate and (b) user capture guidance.

Signals are cached to outputs/photo_quality.json; re-run analysis without recomputing.
Read-only w.r.t. the pipeline (never writes results.csv / bias model).
"""
import csv, json, math, os, statistics as st
from collections import defaultdict
import numpy as np

# reuse run_eval's exact crop extraction (main-guarded, safe to import)
import importlib
re = importlib.import_module('pipeline.run_eval')
load_srgb_array = re.load_srgb_array
decode_raw_srgb = re.decode_raw_srgb
scale_pts = re.scale_pts
extract_pixels_from = re.extract_pixels_from
roi_exposure = re.roi_exposure

CACHE = os.path.join(OUT, 'photo_quality.json')


def roi_blur(arr, pts):
    """Variance of the Laplacian on the ROI's grayscale patch (higher = sharper).
    Note: soil is textured, so this is partly texture; the analysis reports how well
    it predicts error empirically rather than assuming."""
    import cv2
    from PIL import Image, ImageDraw
    H, W = arr.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    m = np.asarray(mask) > 0
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    gray = cv2.cvtColor(arr.astype('uint8'), cv2.COLOR_RGB2GRAY)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop = gray[y0:y1, x0:x1]
    mm = m[y0:y1, x0:x1]
    if crop.size == 0 or mm.sum() < 50:
        return None
    lap = cv2.Laplacian(crop, cv2.CV_64F)
    return float(lap[mm].var())


def frame_signals(arr):
    """Full-frame quality: Laplacian sharpness + clipping + luminance."""
    import cv2
    a = arr.astype('uint8')
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clip = float(np.mean(a.max(axis=2) >= 254))
    f = a.reshape(-1, 3).astype(float) / 255.0
    lum = float(np.mean(0.2126 * f[:, 0] + 0.7152 * f[:, 1] + 0.0722 * f[:, 2]) * 255.0)
    return {'sharp': sharp, 'clip': clip, 'lum': lum}


def compute_signals(force=False):
    if os.path.exists(CACHE) and not force:
        return json.load(open(CACHE))
    manifest = {r['filename']: r for r in csv.DictReader(open(re.MANIFEST))}
    annotations = json.load(open(re.ANNOTATIONS))
    out = {'roi': {}, 'frame': {}}
    for filename, ann in annotations.items():
        m = manifest.get(filename)
        if not m or not m.get('local_path'):
            continue
        if 'samsung' in (m.get('device') or '').lower():
            continue
        post_path = os.path.join(ROOT, m['local_path'])
        if not os.path.exists(post_path):
            continue
        rois = ann.get('rois', {})
        if post_path.lower().endswith('.dng'):
            arr = decode_raw_srgb(post_path)
            if arr is None:
                continue
            sources = [('raw', arr)]
        else:
            arr = load_srgb_array(post_path)
            sources = [('post', arr)]
        for source, img_arr in sources:
            fkey = f'{filename}|{source}'
            out['frame'][fkey] = frame_signals(img_arr)
            for soil_name in ('Dry soil', 'Wet soil'):
                if soil_name not in rois:
                    continue
                pts = rois[soil_name]['pts']
                px = extract_pixels_from(img_arr, pts)
                if len(px) == 0:
                    continue
                ex = roi_exposure(px)
                out['roi'][f'{fkey}|{soil_name}'] = {
                    'blur': roi_blur(img_arr, pts),
                    'clip': ex['clip'], 'lum': ex['lum'],
                }
    json.dump(out, open(CACHE, 'w'))
    print(f'  cached quality signals for {len(out["roi"])} soil ROIs -> photo_quality.json')
    return out


def analyze():
    sig = compute_signals()
    rows = list(csv.DictReader(open(os.path.join(OUT, 'results.csv'))))

    def num(r, k):
        try:
            return float(r[k])
        except Exception:
            return None

    # attach signals to each measurement row
    data = []
    for r in rows:
        err = num(r, 'candidate_dE00')
        if err is None:
            continue
        fkey = f'{r["filename"]}|{r["source"]}'
        ro = sig['roi'].get(f'{fkey}|{r["soil_roi"]}', {})
        fr = sig['frame'].get(fkey, {})
        data.append({'err': err,
                     'soil_clip': num(r, 'soil_clip'), 'soil_lum': num(r, 'soil_lum'),
                     'blur': ro.get('blur'), 'frame_clip': fr.get('clip'),
                     'frame_sharp': fr.get('sharp'),
                     'device': r.get('device'), 'source': r.get('source'),
                     'overexposed': r.get('overexposed') == 'TRUE'})

    def bin_means(vals):
        return st.mean(vals), st.median(vals), len(vals)

    def report(label, keyfn, minn=8):
        g = defaultdict(list)
        for d in data:
            k = keyfn(d)
            if k is not None:
                g[k].append(d['err'])
        print(f'\n--- {label} ---')
        for k in sorted(g, key=lambda x: (isinstance(x, str), x)):
            v = g[k]
            if len(v) >= minn:
                mn, md, n = bin_means(v)
                print(f'   {str(k):20s} n={n:4d}  mean={mn:5.2f}  median={md:5.2f}')
        return g

    def q(key, cuts, labels):
        def fn(d):
            v = d[key]
            if v is None:
                return None
            for c, lab in zip(cuts, labels):
                if v < c:
                    return lab
            return labels[-1]
        return fn

    print(f'outcome = candidate raw dE00 (how far the pre-bias read is from truth)  n={len(data)}')
    report('Soil clipping (blown highlights)', q('soil_clip', [0.001, 0.02, 0.05], ['none', 'mild<2%', 'clip2-5%', 'heavy>5%']))
    report('Soil luminance', q('soil_lum', [50, 90, 160], ['dark<50', 'dim', 'mid', 'bright>160']))
    report('Soil blur (Laplacian var)', q('blur', [30, 120, 400], ['blurry<30', 'soft', 'ok', 'sharp>400']))
    report('Full-frame clipping', q('frame_clip', [0.005, 0.03], ['none', 'some<3%', 'clipped>3%']))
    report('Full-frame sharpness', q('frame_sharp', [40, 150], ['blurry<40', 'ok', 'sharp>150']))
    report('Current overexposed flag', lambda d: 'FLAGGED' if d['overexposed'] else 'ok')

    # standardized effect size (Spearman-ish: correlation of rank signal vs error)
    print('\n--- which signal best predicts a bad read? (rank correlation with error) ---')
    def rankcorr(key):
        xs = [(d[key], d['err']) for d in data if d.get(key) is not None]
        if len(xs) < 30:
            return None, len(xs)
        a = np.array([x[0] for x in xs]); b = np.array([x[1] for x in xs])
        ra = a.argsort().argsort().astype(float); rb = b.argsort().argsort().astype(float)
        return float(np.corrcoef(ra, rb)[0, 1]), len(xs)
    for key, name in [('soil_clip', 'soil clipping'), ('soil_lum', 'soil luminance'),
                      ('blur', 'soil blur'), ('frame_clip', 'frame clipping'),
                      ('frame_sharp', 'frame sharpness')]:
        cc, n = rankcorr(key)
        if cc is not None:
            print(f'   {name:20s} rank-corr = {cc:+.3f}  (n={n})')


if __name__ == '__main__':
    force = '--recompute' in _sys.argv
    if force:
        compute_signals(force=True)
    analyze()
