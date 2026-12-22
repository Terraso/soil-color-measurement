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
Texture-loss damage metric: can we separate a truly-blown soil (flat white region where
clipping erased the grain) from a genuinely-pale clay (bright but still textured)?

Brightness alone can't (both read ~255). Candidates computed on the soil ROI crop:
  clip_any   : frac pixels with ANY channel >=254  (the current, over-broad gate)
  clip_all   : frac pixels with ALL channels >=250 (saturated / pure white = colour lost)
  flat_clip  : frac pixels in a solid 3x3 clipped block (contiguous blown region; ignores
               isolated specular specks and pale-clay grain)  <-- the texture-loss idea
  bright_std : std of luminance among bright pixels (blown=flat ~0, pale clay=grainy >0)
Evaluated against the held-out reading error (alternate rounded dE00): a good damage
metric is HIGH for genuinely-bad readings and LOW for pale-but-correct ones.
"""
import csv, json, os
import numpy as np
import importlib
re = importlib.import_module('pipeline.run_eval')
load_srgb_array = re.load_srgb_array
decode_raw_srgb = re.decode_raw_srgb
scale_pts = re.scale_pts


def roi_crop(arr, pts):
    """Return (crop_rgb float, crop_mask bool) for the ROI polygon bbox."""
    from PIL import Image, ImageDraw
    H, W = arr.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    m = np.asarray(mask) > 0
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None, None
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    return arr[y0:y1, x0:x1].astype(float), m[y0:y1, x0:x1]


def damage_metrics(crop, mask):
    import cv2
    px = crop[mask]                      # soil pixels only
    if len(px) < 50:
        return None
    clip_any = float(np.mean(px.max(axis=1) >= 254))
    clip_all = float(np.mean(px.min(axis=1) >= 250))
    # flat clipped region: 3x3 blocks entirely clipped -> contiguous blow-out
    clipped = ((crop.min(axis=2) >= 250) & mask).astype(np.uint8)
    er = cv2.erode(clipped, np.ones((3, 3), np.uint8))
    flat_clip = float(np.mean(er[mask] > 0))
    lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
    bright = lum >= 240
    bright_std = float(np.std(lum[bright])) if bright.sum() > 10 else float('nan')
    return {'clip_any': clip_any, 'clip_all': clip_all, 'flat_clip': flat_clip,
            'bright_std': bright_std, 'n': int(mask.sum())}


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, 'results.csv'))))
    man = {r['filename']: r for r in csv.DictReader(open(re.MANIFEST))}
    ann = json.load(open(re.ANNOTATIONS))
    # error per (filename, source, soil_roi) — median alternate rounded dE00
    err = {}
    for r in rows:
        try:
            e = float(r['alternate_rounded_dE00'])
        except Exception:
            continue
        err.setdefault((r['filename'], r['source'], r['soil_roi']), []).append(e)
    out = []
    for filename, a in ann.items():
        m = man.get(filename)
        if not m or not m.get('local_path'):
            continue
        if 'samsung' in (m.get('device') or '').lower():
            continue
        p = os.path.join(ROOT, m['local_path'])
        if not os.path.exists(p):
            continue
        rois = a.get('rois', {})
        if p.lower().endswith('.dng'):
            arr = decode_raw_srgb(p)
            if arr is None:
                continue
            sources = [('raw', arr)]
        else:
            arr = load_srgb_array(p)
            sources = [('post', arr)]
        for source, img in sources:
            sc = (lambda q: scale_pts(q, (arr.shape[1], arr.shape[0]), (img.shape[1], img.shape[0]))) \
                 if source == 'raw' else (lambda q: q)
            for soil_name in ('Dry soil', 'Wet soil'):
                if soil_name not in rois:
                    continue
                crop, mask = roi_crop(img, sc(rois[soil_name]['pts']))
                if crop is None:
                    continue
                dm = damage_metrics(crop, mask)
                if dm is None:
                    continue
                e = err.get((filename, source, soil_name))
                dm['err'] = float(np.median(e)) if e else None
                dm['key'] = f'{filename[:22]}|{source}|{soil_name}'
                out.append(dm)

    valid = [d for d in out if d['err'] is not None]
    print(f'{len(valid)} soil ROIs with error\n')
    print('correlation of each candidate metric with reading error (higher = worse read):')
    for k in ('clip_any', 'clip_all', 'flat_clip', 'bright_std'):
        pairs = [(d[k], d['err']) for d in valid if not (isinstance(d[k], float) and np.isnan(d[k]))]
        if len(pairs) > 20:
            a = np.array([x[0] for x in pairs]); b = np.array([x[1] for x in pairs])
            ra = a.argsort().argsort().astype(float); rb = b.argsort().argsort().astype(float)
            print(f'  {k:10s} rank-corr = {np.corrcoef(ra, rb)[0,1]:+.3f}   (n={len(pairs)})')

    print('\nthe acid test — same pale clay (10YR 7/1), dry = fine, wet = genuinely blown:')
    for d in valid:
        if d['key'].startswith('018') or d['key'].startswith('020') and 'Dry' in d['key']:
            print(f"  {d['key'][:34]:34s} err={d['err']:5.2f}  clip_any={d['clip_any']:.3f} "
                  f"clip_all={d['clip_all']:.3f} flat_clip={d['flat_clip']:.3f} bright_std={d['bright_std']:.1f}")

    json.dump(out, open(os.path.join(OUT, 'texture_damage.json'), 'w'))
    print('\nwrote outputs/texture_damage.json')


if __name__ == '__main__':
    main()
