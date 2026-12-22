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
"""Detect over-exposed photos from highlight clipping.

Over-exposure saturates the sensor: bright pixels pile up at 255 and the channel
values are lost (a clipped channel can't carry color). This matters for soil color
because a clipped soil / reference patch can't be white-balanced or read correctly.

Metrics per photo (on the sRGB pixels):
  clip_frac  — fraction of pixels where ANY channel is >= 254 (clipped highlight)
  white_frac — fraction where ALL channels >= 245 (blown-out near-white)
  bright     — fraction where luminance >= 250
  mean_lum   — mean luminance (0..255)
A photo is flagged over-exposed when enough of it is clipped.
"""
import csv, os, sys
import numpy as np
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    try:
        return np.asarray(Image.open(path).convert('RGB'))
    except Exception:
        return None


def metrics(arr):
    a = arr.astype(np.int16)
    clip = float(np.mean((a.max(axis=2) >= 254)))
    clip250 = float(np.mean((a.max(axis=2) >= 250)))
    clip240 = float(np.mean((a.max(axis=2) >= 240)))
    white = float(np.mean((a.min(axis=2) >= 245)))
    lum = (0.2126*a[:, :, 0] + 0.7152*a[:, :, 1] + 0.0722*a[:, :, 2])
    return {
        'clip_frac': clip,
        'clip250': clip250,
        'clip240': clip240,
        'white_frac': white,
        'bright': float(np.mean(lum >= 250)),
        'mean_lum': float(np.mean(lum)),
    }


def is_overexposed(m):
    # over-exposed = hard clipping, OR a large near-clipped/washed highlight tail,
    # OR a very bright overall exposure (soil washed toward white)
    return (m['clip_frac'] > 0.02 or m['white_frac'] > 0.05
            or m['clip240'] > 0.15 or m['mean_lum'] > 175)


def main():
    rows = list(csv.DictReader(open(os.path.join(DATA, 'manifest.csv'))))
    # prefer the JPEG display copy (fast); fall back to the original
    out = []
    for r in rows:
        path = r.get('display_path') or r.get('local_path')
        if not path or not os.path.exists(os.path.join(ROOT, path)):
            path = r.get('local_path')
        if not path or not os.path.exists(os.path.join(ROOT, path)):
            continue
        arr = load(os.path.join(ROOT, path))
        if arr is None:
            continue
        m = metrics(arr)
        out.append({**m, 'device': r.get('device', ''), 'filename': r['filename'],
                    'over': is_overexposed(m)})

    print(f'{len(out)} photos measured\n')
    # by device
    from collections import defaultdict
    by = defaultdict(list)
    for o in out:
        d = o['device'] or '?'
        key = 'OnePlus' if 'OnePlus' in d or 'CPH' in d or 'Nord' in d else ('iPhone' if 'iPhone' in d or 'Apple' in d else ('Samsung' if 'Samsung' in d else d[:12]))
        by[key].append(o)
    print(f'{"device":14}{"n":>4}{"over-exposed":>14}{"mean clip%":>12}{"mean lum":>10}')
    print('-' * 56)
    for k in sorted(by, key=lambda k: -np.mean([o['clip_frac'] for o in by[k]])):
        v = by[k]
        n_over = sum(1 for o in v if o['over'])
        print(f'{k:14}{len(v):>4}{n_over:>10} ({100*n_over/len(v):3.0f}%){100*np.mean([o["clip_frac"] for o in v]):11.1f}%{np.mean([o["mean_lum"] for o in v]):10.1f}')

    print(f'\nworst over-exposed photos (by clip_frac):')
    for o in sorted(out, key=lambda o: -o['clip_frac'])[:15]:
        flag = 'OVER' if o['over'] else '    '
        print(f'  {flag} {o["clip_frac"]*100:5.1f}% clip  {o["white_frac"]*100:5.1f}% white  lum={o["mean_lum"]:5.1f}  {o["device"][:14]:14} {o["filename"][:34]}')


if __name__ == '__main__':
    main()
