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
"""Per-chip grid mapper for a Munsell Soil-Color Chart.

Given a chart ROI + its detected orientation (from munsell_orient), lay a
value x chroma grid over the sheet, sample each chip's colour (avoiding the
circular holes that show the soil behind), and pair each chip with its KNOWN
Munsell value/chroma. That yields (measured -> known) pairs: a soil-gamut
ground-truth set for calibration / accuracy.

The 7.5YR chart layout (from the reference image):
  value steps across : 8/ 7/ 6/ 5/ 4/ 3/ 2.5/   (7 columns)
  chroma steps down  : /8 /6 /4 /3 /2 /1         (6 rows)
Chips are an irregular subset of the 7x6 grid (some value/chroma combos don't exist).
"""
import numpy as np

# 7.5YR Soil-Color Chart axis steps
VALUE_STEPS = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5]   # high -> low
CHROMA_STEPS = [8, 6, 4, 3, 2, 1]                    # high -> low


def _cell_color(cell):
    """Median RGB of a chip, sampling the cell PERIPHERY to avoid the central hole
    (which shows the soil behind) and the white paper gaps."""
    a = cell.astype(float)
    h, w = a.shape[:2]
    if h < 3 or w < 3:
        return None
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((yy - h/2.0)**2 + (xx - w/2.0)**2)
    outside_hole = dist > (0.45 * min(h, w))       # skip the central circular hole
    not_paper = ~((a[:, :, 0] > 200) & (a[:, :, 1] > 200) & (a[:, :, 2] > 200))
    sel = a[outside_hole & not_paper]
    if len(sel) == 0:
        return None
    return np.median(sel, axis=0)


def _chip_bbox(roi):
    """Bounding box of the actual chips: chromatic (brownish) pixels — this excludes the
    white paper margins and the neutral-gray printed labels, so the grid lands on chips."""
    a = roi.astype(int)
    chroma = a.max(axis=2) - a.min(axis=2)
    notwhite = a.max(axis=2) < 205
    mask = (chroma > 15) & notwhite
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, roi.shape[1], roi.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def map_chips(roi, orient, hue='7.5YR'):
    """Return chips: {value, chroma, spec, rgb}. `orient` from munsell_orientation.
    Grid dims follow the axes: the value axis has len(VALUE_STEPS) cells, the chroma
    axis len(CHROMA_STEPS). The grid is fit to the chip bounding box (not the whole
    ROI) so margins/labels don't skew the cell boundaries."""
    x0, y0, x1, y1 = _chip_bbox(roi)
    W, H = x1 - x0, y1 - y0
    if orient['value_axis'] == 'x':
        nx, ny = len(VALUE_STEPS), len(CHROMA_STEPS)   # x=value, y=chroma
    else:
        nx, ny = len(CHROMA_STEPS), len(VALUE_STEPS)   # x=chroma, y=value
    chips = []
    for iy in range(ny):
        for ix in range(nx):
            cx0 = x0 + int(ix * W / nx); cx1 = x0 + int((ix + 1) * W / nx)
            cy0 = y0 + int(iy * H / ny); cy1 = y0 + int((iy + 1) * H / ny)
            cell = roi[cy0:cy1, cx0:cx1]
            rgb = _cell_color(cell)
            if rgb is None:
                continue
            vi, ci = (ix, iy) if orient['value_axis'] == 'x' else (iy, ix)
            v = VALUE_STEPS[len(VALUE_STEPS)-1-vi] if orient['value_dir'] > 0 else VALUE_STEPS[vi]
            c = CHROMA_STEPS[len(CHROMA_STEPS)-1-ci] if orient['chroma_dir'] > 0 else CHROMA_STEPS[ci]
            chips.append({'value': v, 'chroma': c, 'spec': f'{hue} {v}/{c}', 'rgb': rgb})
    return chips
