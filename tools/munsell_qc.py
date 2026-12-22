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
"""Quality checks for auto-tagged Munsell chart chips.

Two failure modes to catch, both described from review:
  1. the ROI is off the chip altogether
  2. the ROI sits on the chip but also covers bare card or the punch hole

And a third signal that needs no per-pixel guesswork:
  3. the chip grid must be CONSISTENT -- value falls monotonically one way and chroma
     rises the other. A misplaced ROI breaks the smooth trend at its cell.

Metrics per chip ROI
  off        fraction of pixels far from the ROI's own median (a clean chip is uniform;
             bare card or hole makes the ROI bimodal)
  bare       fraction of bright, neutral, flat pixels (the card, not the chip)
  hole       fraction of strongly textured pixels (the punch hole shows wood)
  dmono      how far this cell breaks the monotone value/chroma trend of its row/column

Metrics per chip across photos (illuminant-invariant)
  spread     dispersion of (chip - 8/1) within the same photo, across photos. The
             printed chart fixes that difference, so lighting cannot explain a wide
             spread -- it means some ROIs are not on the chip.

Usage: .venv/bin/python tools/munsell_qc.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from run_eval import decode_raw_srgb  # noqa: E402
from munsell_charts import VALUES, CHROMAS, PRESENT  # noqa: E402

ANN = os.path.join(DATA, 'annotations.json')
MAN = os.path.join(DATA, 'manifest.csv')
SHEET = 'Munsell 7.5 YR'


def lab(rgb):
    import colour
    return np.asarray(colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0)), float)


def chip_pixels(img, pts):
    from PIL import Image, ImageDraw
    a = np.asarray(img.convert('RGB')).astype(float) if not isinstance(img, np.ndarray) else img.astype(float)
    H, W = a.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    return a[np.asarray(mask) > 0]


def local_texture(gray):
    """Median absolute deviation from a local median -- wood grain in a punch hole
    scores high, a flat chip or flat card scores low."""
    import cv2
    k = 9
    g = gray.astype(np.float32)
    loc = cv2.blur(g, (k, k))              # local mean; flat chip/card -> near zero
    return np.abs(g - loc)


def qc_chip(px):
    """-> (off, bare, hole) fractions for one chip ROI's pixels."""
    if px is None or len(px) < 30:
        return (1.0, 1.0, 1.0)
    labv = np.array([lab(p) for p in px[:: max(1, len(px) // 400)]])
    med = np.median(labv, axis=0)
    d = np.sqrt(((labv - med) ** 2).sum(axis=1))
    off = float(np.mean(d > 12.0))                       # far from this ROI's own colour

    lum = px.mean(axis=1)
    chroma = px.max(axis=1) - px.min(axis=1)
    grey = gray_of(px)
    tex = local_texture(grey)
    flat = np.median(tex)
    bare = float(np.mean((lum > 195) & (chroma < 22) & (tex < max(2.0, 3 * flat))))
    hole = float(np.mean(tex > 8.0))
    return (off, bare, hole)


def gray_of(px):
    return px @ np.array([0.299, 0.587, 0.114])


def load(path):
    if path.lower().endswith('.dng'):
        return decode_raw_srgb(path)
    from PIL import Image
    import pillow_heif
    pillow_heif.register_heif_opener()
    return np.asarray(Image.open(path).convert('RGB'))


def main():
    ann = json.load(open(ANN))
    man = {r['filename']: r for r in csv.DictReader(open(MAN))}
    rows = []
    for fn, e in sorted(ann.items()):
        rois = e.get('rois') or {}
        chips = {f'{float(v["value"]):g}/{float(v["chroma"]):g}': v
                 for k, v in rois.items()
                 if isinstance(v, dict) and v.get('auto') and (v.get('value') or v.get('chroma'))}
        if len(chips) < 20:
            continue
        m = man.get(fn) or {}
        rel = m.get('display_path') or m.get('local_path')
        if not rel:
            continue
        img = load(os.path.join(ROOT, rel))

        per = {k: qc_chip(chip_pixels(img, c['pts'])) for k, c in chips.items()}
        off = float(np.mean([v[0] for v in per.values()]))
        bare = float(np.mean([v[1] for v in per.values()]))
        hole = float(np.mean([v[2] for v in per.values()]))

        # monotonicity: L* falls as value falls, C* rises as chroma rises
        med_lab = {}
        for k, c in chips.items():
            px = chip_pixels(img, c['pts'])
            if len(px):
                med_lab[k] = lab(np.median(px, axis=0))
        viol = 0
        for c in CHROMAS:
            prev = None
            for v in VALUES:
                k = f'{v:g}/{c:g}'
                if k not in med_lab:
                    continue
                L = med_lab[k][0]
                if prev is not None and L > prev + 1.5:      # value must not rise
                    viol += 1
                prev = L
        for v in VALUES:
            prev = None
            for c in CHROMAS:
                k = f'{v:g}/{c:g}'
                if k not in med_lab:
                    continue
                C = float(np.hypot(*med_lab[k][1:]))
                if prev is not None and C < prev - 1.5:      # chroma must not fall
                    viol += 1
                prev = C

        rows.append({'fn': fn, 'off': off, 'bare': bare, 'hole': hole,
                     'viol': viol, 'flagged': m.get('needs_review') == 'TRUE',
                     'lab': med_lab})
        print(f'  {"REVIEW" if m.get("needs_review")=="TRUE" else "ok    "}  '
              f'off {off:5.3f}  bare {bare:5.3f}  hole {hole:5.3f}  mono-viol {viol:2}   {fn[:44]}')

    print('\nseparation (mean of the photos you called wrong vs right):')
    for metric in ('off', 'bare', 'hole', 'viol'):
        bad = [r[metric] for r in rows if r['flagged']]
        good = [r[metric] for r in rows if not r['flagged']]
        if bad and good:
            print(f'  {metric:6}  wrong {np.mean(bad):7.3f}   right {np.mean(good):7.3f}   '
                  f'ratio {np.mean(bad)/max(1e-6,np.mean(good)):5.1f}x')

    # cross-photo consistency: (chip - 8/1) within a photo, spread across photos
    print('\ncross-photo consistency of (chip - 8/1) in the same photo:')
    allk = sorted({k for r in rows for k in r['lab']})
    spread = {}
    for k in allk:
        ds = []
        for r in rows:
            if k in r['lab'] and '8/1' in r['lab']:
                ds.append(r['lab'][k] - r['lab']['8/1'])
        if len(ds) >= 4:
            spread[k] = np.std(np.array(ds), axis=0)
    if spread:
        s = np.array([v[0] for v in spread.values()])
        print(f'  L* spread across photos: median {np.median(s):.2f}  max {s.max():.2f}')
        worst = sorted(spread.items(), key=lambda kv: -kv[1][0])[:6]
        print('  least consistent chips (L* spread):')
        for k, v in worst:
            print(f'     {k:8} L* sd {v[0]:5.2f}   C* sd {np.hypot(*v[1:]):5.2f}')


if __name__ == '__main__':
    main()
