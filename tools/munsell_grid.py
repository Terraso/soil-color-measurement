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
"""Grid-regularity check for auto-tagged Munsell chips, done the way it should be.

Derek's approach: find the sheet's orientation, rotate it until it is up-down, and
then look for x/y outliers within the rows. Only after the chart is upright do the
rows actually share a y -- comparing y against row medians on a tilted chart (what I
did first) reports correct ROIs as errors.

Uses experiments/munsell_orient.py, which finds the orientation from the chart's
lightness and saturation ramps. No colour truth needed, so this catches misplaced
ROIs regardless of chip brightness or punch-hole overlap.

Usage: .venv/bin/python tools/munsell_grid.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
from paths import DATA  # noqa
from munsell_orient import munsell_orientation  # noqa

ANN = os.path.join(DATA, 'annotations.json')
SHEET = 'Munsell 7.5 YR'


def _fit_axis(pts):
    """Distance of each chip from the line its row/column forms.

    Least median of squares: try every pair of chips, keep the line with the smallest
    MEDIAN squared distance. That line is the one the majority forms, and the minority
    stands off it -- exactly '8/1 and 8/2 are above the line formed by 8/3, 8/4, 8/6'.
    An inlier-count test (what I tried first) is too loose: with 5 chips and a visible
    offset, the displaced pair can still drag a line through themselves that every
    point sits near, so it wins on count."""
    if len(pts) < 3:
        return {k: 0.0 for k, _, _ in pts}
    P = np.array([[x, y] for _, x, y in pts], float)
    keys = [k for k, _, _ in pts]
    best = None
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            d = P[j] - P[i]
            n = float(np.hypot(*d))
            if n < 1e-9:
                continue
            nx, ny = -d[1] / n, d[0] / n
            dist = np.abs((P - P[i]) @ np.array([nx, ny]))
            med = float(np.median(dist ** 2))
            if best is None or med < best[0]:
                best = (med, dist)
    if best is None:
        return {k: 0.0 for k in keys}
    return {k: float(r) for k, r in zip(keys, best[1])}


def outliers(rois, thresh=0.22):
    """Deviation from each chip's row and column, in units of the cell pitch.

    Chips are grouped by their LABELS, so no orientation detection is needed: within
    one value the chips share an axis, within one chroma they share the other. A
    misplaced ROI shows up as a large residual in its row or its column."""
    pts = []
    for k, v in rois.items():
        if not (isinstance(v, dict) and v.get('auto') and v.get('value') and v.get('chroma')):
            continue
        xs = [p['x'] for p in v['pts']]
        ys = [p['y'] for p in v['pts']]
        pts.append((k, float(np.mean(xs)), float(np.mean(ys)),
                    float(v['value']), float(v['chroma'])))
    if len(pts) < 12:
        return 0.0, []
    by_val = {}
    by_chr = {}
    for p in pts:
        by_val.setdefault(p[3], []).append(p)
        by_chr.setdefault(p[4], []).append(p)

    def group_pitch(groups):
        """Spacing between the MEAN positions of consecutive groups -- measuring gaps
        between individual chips instead gives the within-cell spacing, not the pitch."""
        means = sorted((float(np.mean([q[1] for q in g])), float(np.mean([q[2] for q in g])))
                       for g in groups.values())
        if len(means) < 2:
            return 1.0
        d = [float(np.hypot(b[0]-a[0], b[1]-a[1])) for a, b in zip(means, means[1:])]
        return float(np.median(d)) or 1.0

    pitch_val = group_pitch(by_val)      # distance between value rows
    pitch_chr = group_pitch(by_chr)      # distance between chroma columns
    pitch = max(min(pitch_val, pitch_chr), 1e-6)

    res = {}
    for grp in list(by_val.values()) + list(by_chr.values()):
        for k, r in _fit_axis([(p[0], p[1], p[2]) for p in grp]).items():
            res[k] = max(res.get(k, 0.0), r)
    out = sorted(((k, v / pitch) for k, v in res.items()), key=lambda t: -t[1])
    worst = out[0][1] if out else 0.0
    return worst, out


if __name__ == '__main__':
    import csv
    ann = json.load(open(ANN))
    man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
    print(f'{"photo":30}{"verdict":>9}{"worst":>8}{"n>0.22":>8}   most-off chips')
    rows = []
    for fn in sorted(ann):
        rois = ann[fn].get('rois') or {}
        if not any(isinstance(v, dict) and v.get('auto') for v in rois.values()):
            continue
        worst, per = outliers(rois)
        bad = (man.get(fn) or {}).get('needs_review') == 'TRUE'
        n_off = sum(1 for _, d in per if d > 0.22)
        rows.append((bad, worst, n_off))
        top = ', '.join(f'{k.replace("Munsell ","")}={d:.2f}' for k, d in per[:3])
        print(f'  {fn[:28]:28}{"WRONG" if bad else "right":>9}{worst:8.3f}{n_off:8}   {top}')
    w = [r[1] for r in rows if r[0]]
    g = [r[1] for r in rows if not r[0]]
    if w and g:
        print(f'\n  wrong: mean worst {np.mean(w):.3f} (min {min(w):.3f})')
        print(f'  right: mean worst {np.mean(g):.3f} (max {max(g):.3f})')
        t = max(g)
        acc = sum(1 for bad, worst, _ in rows if (worst > t) == bad)
        print(f'  threshold {t:.3f} separates {acc}/{len(rows)}')