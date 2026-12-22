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
from paths import DATA, OUT, ROOT, backup_data  # noqa
#!/usr/bin/env python3
"""Auto-tag the printed chips on a Munsell Soil-Color Chart 7.5YR.

The chart is a FIXED grid: 7 value columns x 6 chroma rows, 35 chips, with a known
absence pattern (/4 has no 2.5, /6 has no 2.5 or 3, /8 has only 5, 6, 7). So once the
chart is located and oriented, the chips fall out by geometry -- there is no per-chip
detection to get wrong.

Pipeline
  1. locate the sheet  -> its annotated quad (or a detected one)
  2. rectify that quad to a canonical frame   (munsell_charts.rectify)
  3. decide the rotation                       (orientation signals below)
  4. place the 35 chips at the learned canonical positions
  5. measure each chip outside its punch hole

Orientation signals, strongest first (a vote; ambiguity -> flag for review):
  * the hue TAB sticks out of one edge of the sheet, and that edge is the RIGHT side
  * the sparse corner: the chips missing from the grid leave one corner bare card
  * colour monotonicity: value falls across the value axis, chroma rises across the other
Everything is scored, and the photo is flagged for review unless one rotation wins
clearly. Silent wrong labels would poison the calibration downstream, so we would
rather ask.

Usage:
  .venv/bin/python tools/munsell_autotag.py learn
  .venv/bin/python tools/munsell_autotag.py apply --n 10 [--seed 0]
  .venv/bin/python tools/munsell_autotag.py apply --only FILENAME
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from munsell_charts import rectify, order_quad, VALUES, CHROMAS, PRESENT  # noqa: E402


def normalise_quad(quad):
    """Corner order so the sheet's long edge always maps to the frame's width.

    order_quad gives TL,TR,BR,BL, but which side of the drawn polygon is "the long
    side" depends on the order the annotator happened to click in. Left alone, one
    photo's chart gets stretched into the frame and another's does not, and the
    learned chip grid no longer fits either. Rotating the corner list so edge 0 is
    the longer side makes every sheet rectify the same way."""
    q = order_quad(quad)
    e0 = float(np.hypot(*(q[1] - q[0])))      # top edge  -> frame width
    e1 = float(np.hypot(*(q[2] - q[1])))      # right edge -> frame height
    if e1 > e0:
        q = np.array([q[1], q[2], q[3], q[0]])
    return q


def rectify_ex(img, quad, size=(1400, 900)):
    """rectify() plus the homography, so we can map points INTO the rectified frame."""
    from PIL import Image
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    W, H = size
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    src = normalise_quad(quad)
    A, B = [], []
    for (u, v), (x, y) in zip(dst, src):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v]); B.append(x)
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v]); B.append(y)
    h = np.linalg.solve(np.array(A), np.array(B))
    Hp = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
    out = img.transform((W, H), Image.PERSPECTIVE, tuple(h), Image.BICUBIC)
    return out, np.linalg.inv(Hp)          # inv maps IMAGE px -> rectified px


def to_rect_norm(invH, pts, size):
    """image px -> normalised rectified (u, v) in 0..1"""
    W, H = size
    out = []
    for p in pts:
        x, y = (p['x'], p['y']) if isinstance(p, dict) else (p[0], p[1])
        v = invH @ np.array([x, y, 1.0])
        out.append((float(v[0] / v[2] / W), float(v[1] / v[2] / H)))
    return out

ANN = os.path.join(DATA, 'annotations.json')
MAN = os.path.join(DATA, 'manifest.csv')
GRID = os.path.join(ROOT, 'tools', 'munsell_chipgrid.json')

SHEET_KEY = 'Munsell 7.5 YR'


# ---------------------------------------------------------------- chip grid
def chip_key(v, c):
    return f'{v:g}/{c:g}'


ALL_CHIPS = [chip_key(v, c) for v in VALUES for c in CHROMAS if PRESENT[(v, c)]]


def _bbox_uv(pts, uv):
    us, vs = zip(*[uv(p) for p in pts])
    return (min(us), min(vs), max(us), max(vs))


def _uv_from_quad(quad):
    """Affine map of image points into the sheet quad's unit square."""
    tl, tr, br, bl = quad
    ex, ey = tr - tl, bl - tl
    den = float(ex[0] * ey[1] - ex[1] * ey[0])
    if abs(den) < 1e-9:
        den = 1e-9

    def uv(p):
        p = np.array([p['x'], p['y'] if isinstance(p, dict) else p[1]], float) if isinstance(p, dict) else np.asarray(p, float)
        d = p - tl
        return ((d[0] * ey[1] - d[1] * ey[0]) / den, (ex[0] * d[1] - ex[1] * d[0]) / den)
    return uv


# 4 rotations of a unit-square bbox, as (u0, v0, u1, v1)
def _rot(b, k):
    u0, v0, u1, v1 = b
    corners = [(u0, v0), (u0, v1), (u1, v0), (u1, v1)]
    f = [lambda u, v: (u, v), lambda u, v: (1 - v, u),
         lambda u, v: (1 - u, 1 - v), lambda u, v: (v, 1 - u)][k]
    us, vs = zip(*[f(u, v) for u, v in corners])
    return (min(us), min(vs), max(us), max(vs))


# ---------------------------------------------------------------- learn
def learn(log=print):
    """Derive each chip's canonical bbox from the hand-annotated sheets.

    Positions are in NORMALISED RECTIFIED coordinates -- the same frame the punch-hole
    detector reports -- so chips and holes can be compared directly."""
    ann = json.load(open(ANN))
    man = {r['filename']: r for r in csv.DictReader(open(MAN))}
    per_photo = {}
    for fn, e in ann.items():
        rois = e.get('rois') or {}
        sheet = rois.get(SHEET_KEY)
        if not isinstance(sheet, dict):
            continue
        mrow = man.get(fn) or {}
        rel = mrow.get('display_path') or mrow.get('local_path')
        if not rel:
            continue
        img = load_img(os.path.join(ROOT, rel))
        rect, invH = rectify_ex(img, sheet['pts'])
        size = rect.size
        chips = {}
        for k, r in rois.items():
            # HAND annotations only: auto-tagged chips are our own output, and learning
            # from them would just fit the grid to its own mistakes
            if isinstance(r, dict) and k.startswith('Munsell') and not r.get('auto') \
                    and (r.get('value') or r.get('chroma')):
                us, vs = zip(*to_rect_norm(invH, r['pts'], size))
                chips[chip_key(float(r['value']), float(r['chroma']))] = (min(us), min(vs), max(us), max(vs))
        if len(chips) == len(ALL_CHIPS):
            per_photo[fn] = chips
    if not per_photo:
        return None

    # canonical orientation = the one where 8/1 sits bottom-left (majority of sheets)
    anchor = (0.07, 0.76)
    norm = {fn: {} for fn in per_photo}
    for fn, chips in per_photo.items():
        b = chips[chip_key(8, 1)]
        k = min(range(4), key=lambda i: (_rot(b, i)[0] - anchor[0]) ** 2 + (_rot(b, i)[1] - anchor[1]) ** 2)
        for key, bb in chips.items():
            norm[fn][key] = _rot(bb, k)

    grid, spread = {}, {}
    for key in ALL_CHIPS:
        a = np.array([norm[fn][key] for fn in norm])
        grid[key] = [float(x) for x in np.median(a, axis=0)]
        spread[key] = [float(x) for x in (a.max(axis=0) - a.min(axis=0))]
    # lattice positions of the cells the chart does NOT have (bare card) — they are
    # what tells the orientation apart, so we learn them too
    col_u, row_v = {}, {}
    for j, v in enumerate(VALUES):
        us = [(grid[chip_key(v, c)][0] + grid[chip_key(v, c)][2]) / 2
              for c in CHROMAS if chip_key(v, c) in grid]
        if us:
            col_u[j] = float(np.mean(us))
    for i, c in enumerate(CHROMAS):
        vs = [(grid[chip_key(v, c)][1] + grid[chip_key(v, c)][3]) / 2
              for v in VALUES if chip_key(v, c) in grid]
        if vs:
            row_v[i] = float(np.mean(vs))
    wcell = float(np.median([grid[k][2] - grid[k][0] for k in grid])) or 0.05
    hcell = float(np.median([grid[k][3] - grid[k][1] for k in grid])) or 0.05
    empty = {}
    for j, v in enumerate(VALUES):
        for i, c in enumerate(CHROMAS):
            if PRESENT[(v, c)] or j not in col_u or i not in row_v:
                continue
            empty[chip_key(v, c)] = [col_u[j] - wcell / 2, row_v[i] - hcell / 2,
                                     col_u[j] + wcell / 2, row_v[i] + hcell / 2]
    out = {'grid': grid, 'empty': empty, 'spread': spread,
           'n_sheets': len(per_photo), 'sheets': sorted(per_photo)}
    json.dump(out, open(GRID, 'w'), indent=1)
    sp = np.array([spread[k] for k in ALL_CHIPS])
    log(f'learned {len(grid)} chip positions from {len(per_photo)} annotated sheets')
    log(f'  residual spread (sheet units): u {sp[:, 0].mean():.4f}  v {sp[:, 2].mean():.4f}  max {sp.max():.4f}')
    return out


# ---------------------------------------------------------------- orientation
def _sample(rect, bbox):
    """(luminance, chroma, texture) of one cell of the rectified sheet."""
    a = np.asarray(rect.convert('RGB')).astype(float)
    H, W = a.shape[:2]
    u0, v0, u1, v1 = bbox
    x0, x1 = int(u0 * W), int(u1 * W)
    y0, y1 = int(v0 * H), int(v1 * H)
    blk = a[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    if blk.size == 0:
        return (0.0, 0.0, 0.0)
    g = blk.mean(axis=2)
    return (float(np.median(g)), float(np.median(blk.max(axis=2) - blk.min(axis=2))),
            float(np.median(np.abs(g - np.median(g)))))


def _rect_stats(rect):
    """Per-cell luminance + chroma over the 7x6 grid, in canonical orientation
    (value 8 -> 2.5 across, chroma /1 -> /8 up)."""
    a = np.asarray(rect.convert('RGB')).astype(float)
    H, W = a.shape[:2]
    out = {}
    for k in range(4):
        img = a if k == 0 else np.rot90(a, k)
        h, w = img.shape[:2]
        cells = {}
        for j, v in enumerate(VALUES):
            for i, c in enumerate(CHROMAS):
                if not PRESENT[(v, c)]:
                    continue
                y0, y1 = int((1 - (i + 1) / len(CHROMAS)) * h), int((1 - i / len(CHROMAS)) * h)
                x0, x1 = int(j / len(VALUES) * w), int((j + 1) / len(VALUES) * w)
                blk = img[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
                if blk.size == 0:
                    continue
                med = np.median(blk.reshape(-1, 3), axis=0)
                cells[(v, c)] = (float(med.mean()), float(med.max() - med.min()))
        out[k] = cells
    return out


def score_orientation(cells):
    """How well does this rotation fit? Higher is better.

    (a) value must fall as we move across the value axis,
    (b) chroma must rise across the chroma axis,
    (c) the cells the grid says are ABSENT must look like bare card (bright, neutral),
    (d) the present cells must not.
    """
    def g(v, c):
        return cells.get((v, c))

    # (a) luminance should decrease with value index
    lv = []
    for i, c in enumerate(CHROMAS):
        row = [(v, g(v, c)) for v in VALUES if g(v, c)]
        if len(row) >= 3:
            vals = [r[0] for r in row]
            lums = [r[1][0] for r in row]
            lv.append(-float(np.corrcoef(vals, lums)[0, 1]) if np.std(lums) > 1 else 0.0)
    s_value = float(np.mean(lv)) if lv else 0.0

    # (b) chroma should increase with chroma index
    lc = []
    for j, v in enumerate(VALUES):
        col = [(c, g(v, c)) for c in CHROMAS if g(v, c)]
        if len(col) >= 3:
            ch = [r[0] for r in col]
            chr_ = [r[1][1] for r in col]
            lc.append(float(np.corrcoef(ch, chr_)[0, 1]) if np.std(chr_) > 1 else 0.0)
    s_chroma = float(np.mean(lc)) if lc else 0.0

    return s_value + s_chroma


def sparse_corner_score(a, k):
    """The absent chips leave one corner bare card. Does this rotation agree?

    Sample the cells the grid says should be EMPTY: they must be brighter and more
    neutral than the cells that should be present."""
    img = a if k == 0 else np.rot90(a, k)
    h, w = img.shape[:2]
    empt, pres = [], []
    for j, v in enumerate(VALUES):
        for i, c in enumerate(CHROMAS):
            y0, y1 = int((1 - (i + 1) / len(CHROMAS)) * h), int((1 - i / len(CHROMAS)) * h)
            x0, x1 = int(j / len(VALUES) * w), int((j + 1) / len(VALUES) * w)
            blk = img[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
            if blk.size == 0:
                continue
            med = np.median(blk.reshape(-1, 3), axis=0)
            (empt if not PRESENT[(v, c)] else pres).append((float(med.mean()), float(med.max() - med.min())))
    if not empt or not pres:
        return 0.0
    e = np.array(empt); p = np.array(pres)
    return float((p[:, 0].mean() - e[:, 0].mean()) + 2.0 * (p[:, 1].mean() - e[:, 1].mean()))


ROT_PT = [lambda u, v: (u, v), lambda u, v: (1 - v, u),
          lambda u, v: (1 - u, 1 - v), lambda u, v: (v, 1 - u)]


def detect_rotation(rect, grid, empty):
    """Return (rotation_k, scores, confident).

    The decisive signal is the PUNCH HOLES. Every chip has one, the bare cells have
    none, and the missing chips follow the chart's asymmetric presence pattern -- so
    where the holes fall tells us the rotation far more reliably than colour does.

    For each candidate rotation the detected holes are mapped into the chart's frame
    and we ask: do they land on the 35 cells that should have chips, and stay off the
    7 that should be bare card? Colour monotonicity is only a tie-breaker."""
    from munsell_charts import find_holes
    W, H = rect.size
    holes = [(x / W, y / H) for x, y, _ in find_holes(rect)]

    def hit(pts, b, tol=0.055):
        cu, cv = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return any(abs(u - cu) < tol and abs(v - cv) < tol for u, v in pts)

    scores, detail = [], []
    for k in range(4):
        # rotate the GRID (same convention as placement) and match the holes to it.
        # The chip ROIs are drawn a little off the hole centres, so we FIT OUT the
        # global shift first -- that makes the match invariant to where exactly the
        # annotator drew, while the lattice PATTERN still has to line up.
        cells = [_rot(b, k) for b in grid.values()]
        centres = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in cells]
        if not holes or not centres:
            scores.append(0.0); detail.append((0, 0)); continue
        P = np.array(holes); C = np.array(centres)

        def nearest(pts):
            d = ((pts[:, None, 0] - C[None, :, 0]) ** 2 + (pts[:, None, 1] - C[None, :, 1]) ** 2)
            j = d.argmin(axis=1)
            return C[j], d[np.arange(len(pts)), j] ** 0.5

        _, dist0 = nearest(P)
        off = np.median(P - nearest(P)[0], axis=0)
        Q = P - off
        near, dist = nearest(Q)
        # residual: how tightly the holes sit on a lattice once shifted
        rms = float(np.sqrt(np.mean(np.minimum(dist, 0.35) ** 2)))
        on_chip = int((dist < 0.055).sum())
        on_bare = sum(1 for b in (empty or {}).values()
                      if any(abs(q[0] - ((b[0]+b[2])/2 + off[0])) < 0.055 and
                             abs(q[1] - ((b[1]+b[3])/2 + off[1])) < 0.055 for q in Q))
        s = -60.0 * rms + 0.6 * on_chip - 1.5 * on_bare - 40.0 * float(np.hypot(*off))
        if len(holes) < 12:                   # no usable holes -> fall back to colour
            s += 0.35 * score_orientation({(v, c): _sample(rect, _rot(grid[chip_key(v, c)], k))
                                           for v in VALUES for c in CHROMAS
                                           if chip_key(v, c) in grid})
        scores.append(float(s))
        detail.append((on_chip, on_bare))

    order = sorted(range(4), key=lambda k: -scores[k])
    best, second = order[0], order[1]
    confident = (scores[best] - scores[second]) >= 4 and detail[best][0] >= 20
    return best, scores, confident


# ---------------------------------------------------------------- place + measure
def measure(rect, bbox):
    """Median RGB of the chip area, with the punch hole excluded.

    The hole is the darkest/most-textured disc at the centre of a chip; sampling the
    bbox minus a central disc keeps it out of the measurement."""
    a = np.asarray(rect.convert('RGB')).astype(float)
    H, W = a.shape[:2]
    u0, v0, u1, v1 = bbox
    x0, x1 = int(u0 * W), int(u1 * W)
    y0, y1 = int(v0 * H), int(v1 * H)
    blk = a[max(0, y0):max(1, y1), max(0, x0):max(1, x1)]
    if blk.size == 0:
        return None, 0
    h, w = blk.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot((xx - w / 2) / max(w / 2, 1), (yy - h / 2) / max(h / 2, 1))
    keep = (d > 0.45) & (d < 1.15)                  # outer ring, hole excluded
    if keep.sum() < 40:
        keep = np.ones((h, w), bool)
    px = blk[keep]
    return tuple(float(x) for x in np.median(px, axis=0)), int(keep.sum())


def place_chips(path, sheet_quad, grid, empty=None):
    """-> (chips, meta). chips = {key: {'pts': [image px]}}"""
    from PIL import Image
    import pillow_heif
    pillow_heif.register_heif_opener()
    img = Image.fromarray(load_img(path)) if path.lower().endswith('.dng') else Image.open(path).convert('RGB')
    rect, invH = rectify_ex(img, sheet_quad)
    H = np.linalg.inv(invH)                 # rectified px -> image px
    rot, scores, confident = detect_rotation(rect, grid, empty)
    rW, rH = rect.size

    a = np.asarray(rect.convert('RGB')).astype(float)
    out = {}
    for key, bb in grid.items():
        # undo the rotation -> this photo's frame, then slide off the punch hole
        cell, _score = clean_cell(a, _rot(bb, rot))
        u0, v0, u1, v1 = cell
        pts = []
        for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            p = H @ np.array([u * rW, v * rH, 1.0])
            pts.append({'x': float(p[0] / p[2]), 'y': float(p[1] / p[2])})
        out[key] = {'pts': pts}
    return out, {'rot90': rot * 90, 'scores': [round(float(x), 2) for x in scores],
                 'confident': bool(confident)}


def contamination(px):
    """off + bare + hole for a block of pixels. A clean chip is uniform; covering the
    punch hole or bare card makes it bimodal. Same measure the QC tool reports."""
    if px is None or len(px) < 25:
        return 9.9
    px = np.asarray(px, float)
    if px.ndim == 2:                      # a flat list of pixels, not an image block
        px = px.reshape(-1, 1, 3)
    # ONE vectorised call, not one per pixel. This loop was 130s of every 131s in
    # place_chips (220k separate colour-science calls, each doing full chromatic
    # adaptation); _lab accepts arrays, so the batch is identical and ~1000x faster.
    sample = px.reshape(-1, 3)[:: max(1, len(px) // 300)]
    lab = _lab(sample)
    if lab.ndim == 1:
        lab = lab.reshape(1, 3)
    med = np.median(lab, axis=0)
    d = np.sqrt(((lab - med) ** 2).sum(axis=1))
    off = float(np.mean(d > 12.0))
    lum = px.mean(axis=2)
    chroma = px.max(axis=2) - px.min(axis=2)
    g = px @ np.array([0.299, 0.587, 0.114])
    import cv2
    tex = np.abs(g - cv2.blur(g.astype(np.float32), (9, 9)))
    tmed = float(np.median(tex))
    bare = float(np.mean((lum > 195) & (chroma < 22) & (tex < max(2.0, 3 * tmed))))
    hole = float(np.mean(tex > 8.0))
    return off + bare + hole


def _lab(rgb):
    import colour
    return np.asarray(colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0)), float)


def clean_cell(a, bbox, frac=0.56):
    """The punch hole sits at the cell centre, so the clean chip area is off-centre.
    Try the four corner sub-windows and keep the least contaminated one."""
    H, W = a.shape[:2]
    u0, v0, u1, v1 = bbox
    x0, x1 = int(u0 * W), int(u1 * W)
    y0, y1 = int(v0 * H), int(v1 * H)
    bw, bh = max(4, x1 - x0), max(4, y1 - y0)
    ww, wh = max(3, int(bw * frac)), max(3, int(bh * frac))
    best = None
    for ox in (0, bw - ww):
        for oy in (0, bh - wh):
            blk = a[y0 + oy: y0 + oy + wh, x0 + ox: x0 + ox + ww]
            if blk.size == 0:
                continue
            c = contamination(blk)
            if best is None or c < best[0]:
                best = (c, (x0 + ox) / W, (y0 + oy) / H, (x0 + ox + ww) / W, (y0 + oy + wh) / H)
    return (bbox, best[0]) if best is None else (best[1:], best[0])


# ---------------- experimental: chip-boundary detector (NOT WIRED IN) ---------
# These two are research from the "is the ROI still on its own chip?" question.
# They detect a box straddling a chip edge and pull it back inside. Measured against
# Derek's hand labels they caught the gross failures but not the subtle ones, and
# flagged some chips he had cleared, so they are deliberately NOT applied by
# apply_tags(). Kept because the chroma-vs-luminance finding below is real and the
# obvious next attempt should start here rather than repeat the luminance work.
def _steps(lab, win):
    """Delta-E between the window before and after each interior position."""
    out = []
    for i in range(win, len(lab) - win):
        left = np.mean(lab[i - win:i], axis=0)
        right = np.mean(lab[i:i + win], axis=0)
        out.append(float(np.sqrt(((left - right) ** 2).sum())))
    return out


def crossing(a, box, win=4, span=130):
    """The largest colour discontinuity lying INSIDE the box, and the nearest one
    just OUTSIDE it. -> (inside_step, inside_at, outside_step, outside_at)

    A box sitting wholly on one chip is uniform, so the biggest step inside it is
    sensor noise. A box that straddles a chip boundary contains a real step.

    This has to work in Lab, not luminance: on the shade-lit charts the chip and the
    bare card behind it differ by ~1 luminance unit but ~4-5 in b*, so every
    brightness-based test is blind to exactly the defect we care about. It also has
    to be a LOCAL step, not a difference from the box median -- the chips carry
    lighting gradients of DeltaE 2-3 that are not boundaries at all.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    if x1 - x0 < 2 * win + 3 or y1 - y0 < 2 * win + 3:
        return 9.9, None, 0.0, None
    a = np.asarray(a, float)
    best_in, at_in = 0.0, None
    best_out, at_out = 0.0, None
    for axis in ('x', 'y'):
        if axis == 'x':
            blk = a[y0:y1, max(0, x0 - span):x1 + span]
            prof = blk.mean(axis=0)
            base = x0 - span if x0 - span >= 0 else 0
            ib, ie = span, span + (x1 - x0)
        else:
            blk = a[max(0, y0 - span):y1 + span, x0:x1]
            prof = blk.mean(axis=1)
            base = y0 - span if y0 - span >= 0 else 0
            ib, ie = span, span + (y1 - y0)
        lab = _lab(prof)                      # one vectorised call, not one per sample
        steps = _steps(lab, win)
        for k, d in enumerate(steps):
            pos = base + k + win
            if ib + win <= k + win <= ie - win:
                if d > best_in:
                    best_in, at_in = d, (axis, pos)
            else:
                if d > best_out:
                    best_out, at_out = d, (axis, pos)
    return best_in, at_in, best_out, at_out


def pull_in(a, box, win=4, thr=1.6, min_side=8):
    """Shrink the box off any boundary it straddles, keeping the largest clean area.

    Returns (new_box, moved) where `moved` says whether anything changed, so the
    caller can report which chips needed a nudge rather than silently rewriting them.
    """
    x0, y0, x1, y1 = [float(v) for v in box]
    changed = False
    for _ in range(12):
        step, at, _o, _ = crossing(a, (x0, y0, x1, y1), win=win)
        if at is None or step <= thr:
            break
        axis, pos = at
        # drop whichever side of the step is smaller, so we stay on the dominant
        # region (the chip) rather than being pushed onto a sliver of card
        if axis == 'x':
            left, right = pos - x0, x1 - pos
            if left < right:
                x0 = max(x0, pos + win)
            else:
                x1 = min(x1, pos - win)
            if x1 - x0 < min_side:
                break
        else:
            top, bot = pos - y0, y1 - pos
            if top < bot:
                y0 = max(y0, pos + win)
            else:
                y1 = min(y1, pos - win)
            if y1 - y0 < min_side:
                break
        changed = True
    return (x0, y0, x1, y1), changed


# ---------------------------------------------------------------- apply
def load_img(path):
    if path.lower().endswith('.dng'):
        from run_eval import decode_raw_srgb
        return decode_raw_srgb(path)
    from PIL import Image
    import pillow_heif
    pillow_heif.register_heif_opener()          # .HEIC support
    return np.asarray(Image.open(path).convert('RGB'))


def apply_tags(filenames, override=True, log=print, backup=True):
    """Write chip ROIs for the given photos and flag them for review.

    override=True  -> clear the chip ROIs each photo already has, then place fresh
                      ones. ONLY chips: the human-drawn whole-sheet outline and every
                      other ROI are left alone.
    override=False -> non-destructive; only place chips that are missing.
    backup=True    -> timestamped copies of the data files before any write.
    """
    grid_data = json.load(open(GRID)) if os.path.exists(GRID) else learn(log=log)
    if not grid_data:
        return {'error': 'no annotated sheets to learn from'}
    grid = grid_data['grid']
    empty = grid_data.get('empty', {})

    ann = json.load(open(ANN))
    man_rows = list(csv.DictReader(open(MAN)))
    man = {r['filename']: r for r in man_rows}
    light_of = {}
    for r in man_rows:
        try:
            sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
            from parse_filename import parse_filename
            lt = parse_filename(r['filename']).get('light_types') or []
            light_of[r['filename']] = lt[0] if len(lt) == 1 else ''
        except Exception:
            light_of[r['filename']] = ''

    updated, flagged, skipped = [], [], []
    # Exactly the changes we make, keyed by filename. Kept separate so the write at
    # the end can MERGE instead of flushing this whole in-memory copy -- see below.
    touched, man_patch, removed = {}, {}, {}

    if backup:
        backup_data('autotag')
    for fn in filenames:
        e = ann.get(fn)
        sheet = (e or {}).get('rois', {}).get(SHEET_KEY)
        if not isinstance(sheet, dict):
            skipped.append((fn, 'no sheet ROI'))
            continue
        m = man.get(fn) or {}
        if not m.get('local_path'):
            skipped.append((fn, 'no local file'))
            continue
        full = os.path.join(ROOT, m['local_path'])
        if not os.path.exists(full):
            skipped.append((fn, 'file missing'))
            continue
        try:
            chips, meta = place_chips(full, sheet['pts'], grid, empty)
        except Exception as exc:
            skipped.append((fn, f'{type(exc).__name__}: {exc}'))
            continue

        rois = e.setdefault('rois', {})
        light = sheet.get('light') or light_of.get(fn) or ''
        if override:
            # "clear existing tags JUST for the processes that are selected": chips
            # only. The whole-sheet outline has no value/chroma, so it survives.
            drop = [n for n, v in rois.items()
                    if isinstance(v, dict) and (v.get('value') or v.get('chroma'))]
            if drop:
                removed[fn] = drop
                for n in drop:
                    rois.pop(n, None)
        wrote = 0
        for key, spec in chips.items():
            v, c = key.split('/')
            roi_key = f'Munsell {key}'
            if not override and isinstance(rois.get(roi_key), dict):
                continue
            rois[roi_key] = {'role': 'ref', 'type': SHEET_KEY,
                             'value': v, 'chroma': c, 'light': light,
                             'pts': spec['pts'], 'auto': True}
            touched.setdefault(fn, {})[roi_key] = rois[roi_key]
            wrote += 1
        if wrote:
            updated.append((fn, meta, wrote))
            if not meta.get('confident'):
                flagged.append(fn)

    # review flag: everything we touched, and especially anything orientation-unsure
    for fn, meta, _ in updated:
        if fn in man:
            p = man_patch.setdefault(fn, {'needs_review': 'TRUE'})
            if fn in flagged:
                p['notes'] = (((man.get(fn) or {}).get('notes') or '')
                              + ' auto-munsell: orientation ambiguous').strip()

    # MERGE our changes into whatever is on disk right now -- never flush the copy we
    # read at the start. This runs for many minutes over RAW/HEIC files, and while it
    # runs someone can be hand-correcting chips in the review tool. A wholesale write
    # would silently erase those edits (it did, once). We only ever add or replace the
    # chip ROIs we placed and the review flags we set, so merge exactly those.
    cur = json.load(open(ANN))
    for fn, adds in touched.items():
        cur.setdefault(fn, {}).setdefault('rois', {}).update(adds)
    for fn, names in removed.items():
        rois = cur.get(fn, {}).get('rois') or {}
        for n in names:
            rois.pop(n, None)
    json.dump(cur, open(ANN, 'w'), indent=2)

    cur_rows = list(csv.DictReader(open(MAN)))
    by_fn = {r['filename']: r for r in cur_rows}
    for fn, patch in man_patch.items():
        row = by_fn.get(fn)
        if row is not None:
            row.update(patch)
    with open(MAN, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cur_rows[0].keys()))
        w.writeheader(); w.writerows(cur_rows)
    return {'updated': updated, 'flagged': flagged, 'skipped': skipped}


def _flag_matching(test, label):
    """Set needs_review=TRUE on every photo whose ROIs satisfy `test`.

    Merges into the manifest as it stands right now rather than rewriting a copy read
    earlier, so a tag run in flight cannot clobber it and vice versa.
    """
    ann = json.load(open(ANN))
    targets = [fn for fn, e in ann.items() if test(fn, e.get('rois') or {})]
    cur_rows = list(csv.DictReader(open(MAN)))
    by_fn = {r['filename']: r for r in cur_rows}
    changed = missing = 0
    for fn in targets:
        row = by_fn.get(fn)
        if row is None:
            missing += 1
            continue
        if (row.get('needs_review') or '').upper() != 'TRUE':
            row['needs_review'] = 'TRUE'
            changed += 1
    if changed:
        with open(MAN, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cur_rows[0].keys()))
            w.writeheader(); w.writerows(cur_rows)
    note = f' ({missing} not in the manifest)' if missing else ''
    print(f'{len(targets)} photos {label}; flagged {changed} of them as needs_review{note}')
    return 0


def flag_missing():
    """Mark every photo that has a Munsell sheet ROI but no chip ROI as needs_review.

    Those are the sheets whose chips nothing has placed yet, so nothing else would
    ever flag them -- they would sit invisible while the chart goes untagged.
    """
    def test(fn, rois):
        has_sheet = isinstance(rois.get(SHEET_KEY), dict)
        has_chip = any(isinstance(v, dict) and (v.get('value') or v.get('chroma'))
                       for v in rois.values())
        return has_sheet and not has_chip
    return _flag_matching(test, 'have a Munsell sheet but no chip ROI')


def flag_soil_sheets():
    """Mark every photo with BOTH a Munsell sheet and at least one soil ROI.

    These carry the real measurement content -- the chart anchors the colour and the
    soil is what we are actually measuring -- so a misplaced chip silently corrupts
    the reading. The auto-tagger does not reliably set the flag itself: 19 of 129 such
    photos escaped it, which is exactly the gap this closes.
    """
    def test(fn, rois):
        has_sheet = isinstance(rois.get(SHEET_KEY), dict)
        has_soil = any(isinstance(v, dict) and v.get('role') == 'soil' for v in rois.values())
        return has_sheet and has_soil
    return _flag_matching(test, 'have a Munsell sheet and soil')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('learn')
    ap3 = sub.add_parser('flag-missing',
                         help='mark photos with a Munsell sheet but no chip ROI as needs_review')
    ap4 = sub.add_parser('flag-soil-sheets',
                         help='mark photos with a Munsell sheet AND soil as needs_review')
    ap2 = sub.add_parser('apply')
    ap2.add_argument('--n', type=int, default=10)
    ap2.add_argument('--seed', type=int, default=0)
    ap2.add_argument('--only', default='')
    args = ap.parse_args()

    if args.cmd == 'learn':
        return 0 if learn() else 1
    if args.cmd == 'flag-missing':
        return flag_missing()
    if args.cmd == 'flag-soil-sheets':
        return flag_soil_sheets()

    ann = json.load(open(ANN))
    if args.only:
        names = [s for s in args.only.split(',') if s]
    else:
        # random sheets that do NOT already have chip annotations
        cands = [fn for fn, e in ann.items()
                 if isinstance((e.get('rois') or {}).get(SHEET_KEY), dict)
                 and not any(isinstance(v, dict) and (v.get('value') or v.get('chroma'))
                             for v in (e.get('rois') or {}).values())]
        random.Random(args.seed).shuffle(cands)
        names = cands[:args.n]
        print(f'{len(cands)} untagged sheets available; tagging {len(names)} (seed {args.seed})')

    res = apply_tags(names)
    if res.get('error'):
        print('error:', res['error']); return 1
    for fn, meta, n in res['updated']:
        flag = '' if meta['confident'] else '   <-- ORIENTATION AMBIGUOUS'
        print(f'  {n} chips  rot90={meta["rot90"]:3}  scores={meta["scores"]}  {fn[:46]}{flag}')
    for fn, why in res['skipped']:
        print(f'  skipped  {why:22} {fn[:46]}')
    print(f'\ntagged {len(res["updated"])} photos, '
          f'{len(res["flagged"])} flagged for ambiguous orientation, '
          f'{len(res["skipped"])} skipped')
    print('all tagged photos are marked needs_review in the manifest')
    return 0


if __name__ == '__main__':
    sys.exit(main())