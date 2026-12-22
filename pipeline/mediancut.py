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
"""App-faithful MedianCut — a Python port of the Terraso app's
`dngdecoder::dominantLinearRgb` (dev-client/modules/dng-decoder/cpp/MedianCut.cpp,
PR #3402). Implements the app's `dominantColor` (production color-detection) exactly:

  1. 5-bit-per-channel histogram (32^3 bins) over the gamma-sRGB pixels.
  2. Iteratively split the largest vbox (by pixel count, ties by volume) along its
     longest axis at the median cumulative count, until 5 vboxes (or unsplittable).
  3. Return the centroid (count-weighted bin-centre) of the LARGEST vbox.

This is the "most common colour in the ROI, ignoring a few off-tone spots."
Inputs and output are gamma-sRGB bytes (0..255). The app's C++ gamma-decodes its
centroid to linear because its DNG path is linear; our pipeline is sRGB end-to-end
(as the app's JPEG path is), so we keep the centroid in sRGB — the same number the
app's quantize-based JPEG path returns.
"""
import numpy as np

KBITS = 5
KBINS = 1 << KBITS        # 32
KSHIFT = 8 - KBITS        # 3
NTARGET = 5               # kMedianCutTargetVBoxes (QUANTIZATION_COLOR_COUNT)


class VBox:
    __slots__ = ('r1', 'r2', 'g1', 'g2', 'b1', 'b2', 'count', 'volume')

    def __init__(self, r1, r2, g1, g2, b1, b2, count=0, volume=0):
        self.r1, self.r2 = r1, r2
        self.g1, self.g2 = g1, g2
        self.b1, self.b2 = b1, b2
        self.count, self.volume = count, volume


def _tighten(histo, box):
    """Shrink box to the bounding cuboid over populated bins; recompute count+volume."""
    rMin = gMin = bMin = KBINS
    rMax = gMax = bMax = -1
    cnt = 0
    for (r, g, b), n in histo.items():
        if box.r1 <= r <= box.r2 and box.g1 <= g <= box.g2 and box.b1 <= b <= box.b2:
            cnt += n
            if r < rMin: rMin = r
            if r > rMax: rMax = r
            if g < gMin: gMin = g
            if g > gMax: gMax = g
            if b < bMin: bMin = b
            if b > bMax: bMax = b
    if cnt == 0:
        box.count = 0
        box.volume = 0
        return box
    box.r1, box.r2 = rMin, rMax
    box.g1, box.g2 = gMin, gMax
    box.b1, box.b2 = bMin, bMax
    box.count = cnt
    box.volume = (rMax - rMin + 1) * (gMax - gMin + 1) * (bMax - bMin + 1)
    return box


def _split(histo, box):
    """Split along the longest axis at the median cumulative count (median-cut)."""
    rr = box.r2 - box.r1
    gr = box.g2 - box.g1
    br = box.b2 - box.b1
    # axis selection matches the C++ (note G uses >=, B uses >)
    axis = 0  # R
    if gr >= rr and gr >= br:
        axis = 1  # G
    elif br > rr and br > gr:
        axis = 2  # B

    lo = (box.r1, box.g1, box.b1)[axis]
    hi = (box.r2, box.g2, box.b2)[axis]
    counts = [0] * KBINS
    total = 0
    for i in range(lo, hi + 1):
        n = 0
        for (r, g, b), cnt in histo.items():
            if not (box.r1 <= r <= box.r2 and box.g1 <= g <= box.g2 and box.b1 <= b <= box.b2):
                continue
            if (axis == 0 and r != i) or (axis == 1 and g != i) or (axis == 2 and b != i):
                continue
            n += cnt
        counts[i] = n
        total += n

    half = total // 2
    cum = 0
    split = lo
    for i in range(lo, hi + 1):
        cum += counts[i]
        if cum >= half:
            split = i
            break
    if split == hi and split > lo:
        split -= 1

    left = VBox(box.r1, box.r2, box.g1, box.g2, box.b1, box.b2)
    right = VBox(box.r1, box.r2, box.g1, box.g2, box.b1, box.b2)
    if axis == 0:
        left.r2 = split; right.r1 = split + 1
    elif axis == 1:
        left.g2 = split; right.g1 = split + 1
    else:
        left.b2 = split; right.b1 = split + 1
    _tighten(histo, left)
    _tighten(histo, right)
    return left, right


def _centroid(histo, box):
    """Count-weighted mean of populated bins, rounded to bin centre (r<<3)+4."""
    sR = sG = sB = sN = 0
    for (r, g, b), n in histo.items():
        if not (box.r1 <= r <= box.r2 and box.g1 <= g <= box.g2 and box.b1 <= b <= box.b2):
            continue
        sR += n * ((r << KSHIFT) + (1 << (KSHIFT - 1)))
        sG += n * ((g << KSHIFT) + (1 << (KSHIFT - 1)))
        sB += n * ((b << KSHIFT) + (1 << (KSHIFT - 1)))
        sN += n
    if sN == 0:
        return (0.0, 0.0, 0.0)
    return (sR / sN, sG / sN, sB / sN)   # float centroid (C++ LinearRgbF is float; the 5-bit bin centres stay as the app does)


def dominant_srgb(pixels):
    """App-faithful dominant colour (MedianCut.cpp). pixels: (N,3) gamma-sRGB 0..255.
    Returns (R,G,B) gamma-sRGB bytes — the centroid of the largest median-cut vbox."""
    px = np.asarray(pixels, float)
    if px.ndim != 2 or px.shape[0] == 0:
        return (0.0, 0.0, 0.0)
    if px.shape[0] == 1:
        return tuple(float(v) for v in np.clip(px[0], 0, 255))

    # 1. 5-bit histogram
    q = (np.clip(px, 0, 255).astype(np.int64)) >> KSHIFT
    histo = {}
    for r, g, b in q:
        k = (int(r), int(g), int(b))
        histo[k] = histo.get(k, 0) + 1

    # 2. seed vbox over the populated range
    rs = [k[0] for k in histo]; gs = [k[1] for k in histo]; bs = [k[2] for k in histo]
    seed = VBox(min(rs), max(rs), min(gs), max(gs), min(bs), max(bs))
    _tighten(histo, seed)
    if seed.count == 0:
        return (0.0, 0.0, 0.0)

    # 3. split largest (count desc, tie volume desc) until 5 vboxes / unsplittable
    boxes = [seed]
    loops = 0
    while len(boxes) < NTARGET and loops < 1000:
        loops += 1
        # pick the largest: max count, tie max volume (mirrors C++ priority_queue)
        top_i = max(range(len(boxes)), key=lambda i: (boxes[i].count, boxes[i].volume))
        top = boxes[top_i]
        if top.r1 == top.r2 and top.g1 == top.g2 and top.b1 == top.b2:
            break  # unsplittable
        boxes.pop(top_i)
        left, right = _split(histo, top)
        if left.count > 0:
            boxes.append(left)
        if right.count > 0:
            boxes.append(right)

    # 4. centroid the largest-by-count vbox
    boxes.sort(key=lambda b: b.count, reverse=True)
    return _centroid(histo, boxes[0])