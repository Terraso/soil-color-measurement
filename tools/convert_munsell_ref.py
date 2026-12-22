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
"""Convert the Multi-Ref Munsell dataset's ROIs into our annotation format.

run.json holds per-chip `sample_rect` (x, y, w, h) and per-card rects, but nowhere
does it say what image space those coordinates live in. They are NOT the photo's
pixel space: the extents max out near 845x1261 on a 4080x3060 photo.

We recover the transform from the data itself. run.json also stores
`raw_linear_rgb` -- the un-white-balanced colour their pipeline sampled from each
rect. That is a direct fingerprint of the pixel content, so we search over
(rotation, scale) and keep whichever reproduces their own numbers best. Nothing is
assumed about the working-image size.

Result, measured across the set: the rects live in a PORTRAIT ~900x1200 scaling of
the photo. Most photos need exif_transpose only; a few need an extra 90 deg turn.
Mean linear error at the fitted transform is ~0.005 (0.5%).

Usage: .venv/bin/python tools/convert_munsell_ref.py
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))

RUN = os.path.join(ROOT, 'archive', 'review', 'munsell_sample', 'run.json')
PHOTOS = os.path.join(ROOT, 'munsell_ref', 'photos')
OUT_JSON = os.path.join(ROOT, 'munsell_ref', 'annotations.json')

# their card name -> our ROI type name
CARD_MAP = {
    'whibal': 'WhiBal (Gray)',        # their whibal rect is the grey patch
    'postit': 'Yellow Postit',
    'greycard': '18% Gray',
    'white': 'Printer paper',
}


def _linear(rgb255):
    m = np.asarray(rgb255, float) / 255.0
    return np.where(m <= 0.04045, m / 12.92, ((m + 0.055) / 1.055) ** 2.4)


def fit_transform(A, rects, raws):
    """Find (rot90, scale) whose sampling best reproduces their raw_linear_rgb."""
    best = None
    for rot in range(4):
        R = np.rot90(A, rot)
        for s in np.arange(2.9, 3.9, 0.02):
            err, n = 0.0, 0
            for r, raw in zip(rects, raws):
                x0, y0 = int(r['x'] * s), int(r['y'] * s)
                x1, y1 = int((r['x'] + r['w']) * s), int((r['y'] + r['h']) * s)
                px = R[max(0, y0):y1, max(0, x0):x1]
                if px.size == 0:
                    continue
                med = np.median(px.reshape(-1, 3), axis=0)
                err += float(np.abs(_linear(med) - np.asarray(raw, float)).sum())
                n += 1
            if n:
                e = err / n
                if best is None or e < best[0]:
                    best = (e, rot, float(s))
    return best


def main():
    run = json.load(open(RUN))
    # one entry per (label, format); the ones with cells
    # raw and photo captures of the same shot have DIFFERENT sample_rect, so a rect
    # must be paired with the image format it was measured on
    by_label = {}
    for x in run['captures']:
        if x.get('cells') and x.get('capture_format') == 'photo' and x['label'] not in by_label:
            by_label[x['label']] = x

    files = {}
    for root, _, names in os.walk(PHOTOS):
        for f in names:
            if f.lower().endswith(('.jpg', '.jpeg')):
                files[f.rsplit('.', 1)[0]] = os.path.join(root, f)

    out = {}
    report = []
    for label, cap in sorted(by_label.items()):
        path = files.get(label)
        if not path:
            continue
        from PIL import Image, ImageOps
        import pillow_heif
        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(path).convert('RGB'))
        A = np.asarray(im).astype(float)

        cells = [c for c in cap['cells'] if c.get('sample_rect') and c.get('raw_linear_rgb')]
        rects = [c['sample_rect'] for c in cells]
        raws = [c['raw_linear_rgb'] for c in cells]
        fit = fit_transform(A, rects, raws)
        if fit is None:
            continue
        err, rot, s = fit
        H0, W0 = A.shape[:2]           # the UNROTATED (exif-transposed) frame

        def to_pts(r):
            x0, y0 = r['x'] * s, r['y'] * s
            x1, y1 = (r['x'] + r['w']) * s, (r['y'] + r['h']) * s
            # np.rot90 rotates the IMAGE; to land the points back in the unrotated
            # frame we apply the INVERSE rotation to the coordinates. (Earlier this
            # applied the forward one again, which happened to be right only for
            # rot=2 and silently broke the 13 rot=270 photos.)
            def unrot(x, y):
                if rot == 0: return (x, y)
                if rot == 1: return (W0 - y, x)
                if rot == 2: return (W0 - x, H0 - y)
                return (y, H0 - x)
            return [{'x': float(a), 'y': float(b)} for a, b in
                    (unrot(x0, y0), unrot(x1, y0), unrot(x1, y1), unrot(x0, y1))]

        rois = {}
        for c in cells:
            parts = c['expected_notation'].split()
            hue = parts[0]
            v, ch = parts[1].split('/')
            key = f'Munsell {float(v):g}/{float(ch):g}'
            rois[key] = {'role': 'ref', 'type': f'Munsell {hue}', 'value': str(float(v)),
                         'chroma': str(float(ch)), 'hue': hue, 'light': '',
                         'pts': to_pts(c['sample_rect']), 'auto': True,
                         'expected': c['expected_notation']}
        for rc in (cap.get('ref_cards') or []):
            r = rc.get('sample_rect')
            nm = CARD_MAP.get(rc.get('name'))
            if not r or not nm:
                continue
            rois[nm] = {'role': 'ref', 'type': nm, 'light': '', 'pts': to_pts(r), 'auto': True}
        if not rois:
            continue
        out[os.path.basename(path)] = {
            'rois': rois,
            'page': cap.get('page'),
            'device': (cap.get('image_metadata') or {}).get('model', ''),
            'rot90': rot, 'scale': round(s, 4), 'fit_err': round(err, 5),
        }
        report.append((label, rot, s, err, len(rois)))

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(out, open(OUT_JSON, 'w'), indent=1)
    print(f'converted {len(out)} photos -> {OUT_JSON}')
    print(f'  {"photo":44}{"rot":>5}{"scale":>8}{"fit err":>10}{"rois":>6}')
    for label, rot, s, err, n in report:
        print(f'  {label[:42]:42}{rot*90:5}{s:8.3f}{err:10.4f}{n:6}')
    if report:
        e = [r[3] for r in report]
        print(f'\\n  fit error: mean {np.mean(e):.4f}  max {np.max(e):.4f}')
        from collections import Counter
        print('  rotations used:', dict(Counter(r[1] * 90 for r in report)))


if __name__ == '__main__':
    main()