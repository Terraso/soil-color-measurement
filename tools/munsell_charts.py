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
"""Munsell Soil-Color Chart 7.5YR — locate and measure the printed chips.

Why this exists: the 7.5YR chart is a grid of chips with NOMINAL Munsell values, so
it gives us known targets that need no spectrometer and no human book-reading. That
makes it the right instrument for (a) the value/chroma response curve and (b) a
measurement-noise estimate from repeated shots of the same printed chip.

Every chip has a punch hole through it, so measurements deliberately sample the
coloured area OUTSIDE the hole.

Layout is the official 2009 Revision 7.5YR page (verified against
https://soils.uga.edu/files/2016/08/Munsell.pdf, page 4, and against our own photos):
  7 value columns  8/ 7/ 6/ 5/ 4/ 3/ 2.5/
  6 chroma rows    /1 /2 /3 /4 /6 /8
  35 chips;  /4 has no 2.5, /6 has no 2.5 or 3, /8 has only 5, 6, 7.

Orientation is self-calibrating: the lightest column is value 8, the most saturated
row is chroma 8. Nothing depends on which way the annotator drew the polygon.

Usage:
  .venv/bin/python tools/munsell_charts.py <photo-or-display-copy> [annotated_out.png]
"""
import sys, os, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline'))

VALUES = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.5]      # value per column
CHROMAS = [1, 2, 3, 4, 6, 8]                      # chroma per row

PRESENT = {}
for _v in VALUES:
    for _c in CHROMAS:
        ok = not ((_c == 4 and _v == 2.5)
                  or (_c == 6 and _v in (2.5, 3.0))
                  or (_c == 8 and _v not in (5.0, 6.0, 7.0)))
        PRESENT[(_v, _c)] = ok
N_CHIPS = sum(PRESENT.values())


# ---------------------------------------------------------------- geometry
def order_quad(pts):
    """-> TL, TR, BR, BL regardless of how the annotator drew the polygon.
    Accepts [{'x':..,'y':..}, ...] (the annotation format) or an (N,2) array."""
    if len(pts) and isinstance(pts[0], dict):
        pts = [[p['x'], p['y']] for p in pts]
    pts = np.asarray(pts, float)
    if pts.shape[0] > 4:                       # extra points -> convex hull corners
        from scipy.spatial import ConvexHull
        pts = pts[ConvexHull(pts).vertices]
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    start = order[np.argmin(pts[order].sum(axis=1))]
    order = np.roll(order, -int(np.where(order == start)[0][0]))
    tl, tr, br, bl = pts[order]
    if tr[1] > br[1]:
        order = order[::-1]
        tl, tr, br, bl = pts[order]
    return np.array([tl, tr, br, bl], float)


def rectify(img, quad, size=(1400, 900)):
    """Perspective-rectify the sheet polygon. PIL maps OUTPUT -> INPUT."""
    from PIL import Image
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    W, H = size
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    src = order_quad(quad)
    A, B = [], []
    for (u, v), (x, y) in zip(dst, src):
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v]); B.append(x)
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v]); B.append(y)
    h = np.linalg.solve(np.array(A), np.array(B))
    return img.transform((W, H), Image.PERSPECTIVE, tuple(h), Image.BICUBIC)


# ---------------------------------------------------------------- holes + lattice
def find_holes(rect):
    """Punch-hole circles. Radius is constrained tightly: the holes are the only
    large circles of one consistent size on the sheet."""
    import cv2
    a = np.asarray(rect.convert('RGB'))
    g = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (7, 7), 1.5)
    W = a.shape[1]
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.05, minDist=int(W * 0.060),
                         param1=110, param2=26,
                         minRadius=int(W * 0.030), maxRadius=int(W * 0.052))
    if c is None:
        return []
    return sorted([(float(x), float(y), float(r)) for x, y, r in c[0]],
                  key=lambda t: (round(t[1] / 25), t[0]))


def _cluster(vals, k, tol):
    """Split 1-D positions into groups; gaps > tol break groups."""
    vals = sorted(vals)
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] > tol:
            groups.append([])
        groups[-1].append(v)
    return [float(np.mean(g)) for g in groups if g]


def _lattice_axis(vals, k, tol):
    """Cluster into exactly k bands, widening the gap tolerance until it works."""
    for f in (1.0, 1.4, 1.9, 2.6):
        g = _cluster(vals, k, tol * f)
        if len(g) == k:
            return g
    return None


def fit_lattice(holes, rect):
    """Fit the chip lattice to the detected holes.

    Returns (cells, axes) where cells is {(ci, ri): (x, y, r, detected)} and axes is
    (col_positions, row_positions, spacing_x, spacing_y, ncol, nrow). The chart may be
    rotated 0 or 90 degrees in the rectified image, so both are tried and the one that
    resolves to 7x6 / 6x7 wins."""
    if len(holes) < 12:
        return {}, None
    xs = [h[0] for h in holes]
    ys = [h[1] for h in holes]
    rx = float(np.median([h[2] for h in holes]))
    for (nxc, nyc) in ((len(VALUES), len(CHROMAS)), (len(CHROMAS), len(VALUES))):
        colx = _lattice_axis(xs, nxc, 2.2 * rx)
        rowy = _lattice_axis(ys, nyc, 2.2 * rx)
        if not colx or not rowy:
            continue
        sx = float(np.median(np.diff(colx))) if len(colx) > 1 else 2.5 * rx
        sy = float(np.median(np.diff(rowy))) if len(rowy) > 1 else 2.5 * rx
        cells = {}
        for (x, y, r) in holes:
            ci = int(np.argmin([abs(x - c) for c in colx]))
            ri = int(np.argmin([abs(y - c) for c in rowy]))
            if abs(x - colx[ci]) < 0.8 * sx and abs(y - rowy[ri]) < 0.8 * sy:
                cells.setdefault((ci, ri), (x, y, r, True))
        if len(cells) < 12:
            continue
        for ci, cx in enumerate(colx):
            for ri, cy in enumerate(rowy):
                cells.setdefault((ci, ri), (cx, cy, rx, False))
        return cells, (colx, rowy, sx, sy, nxc, nyc)
    return {}, None


# ---------------------------------------------------------------- measuring
def measure_chip(rect, cx, cy, r):
    """Median RGB of the coloured area AROUND the hole (never inside it)."""
    a = np.asarray(rect.convert('RGB')).astype(float)
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - cx, yy - cy)
    ring = (d > 1.24 * r) & (d < 1.80 * r) & (xx > 1) & (xx < W - 1) & (yy > 1) & (yy < H - 1)
    if ring.sum() < 60:
        return None, 0
    return tuple(float(v) for v in np.median(a[ring], axis=0)), int(ring.sum())


def _rgb_to_lab(rgb):
    import colour
    return np.asarray(colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0)), float)


# ---------------------------------------------------------------- driver
def analyse(path, quad):
    from PIL import Image
    rect = rectify(Image.open(path).convert('RGB'), quad)
    holes = find_holes(rect)
    cells, axes = fit_lattice(holes, rect)
    if not cells:
        return {'rect': rect, 'cells': {}, 'chips': [], 'n_holes': len(holes), 'ok': False}

    colx, rowy, sx, sy, nxc, nyc = axes
    sampled = {}
    for (ci, ri), (x, y, r, det) in cells.items():
        rgb, n = measure_chip(rect, x, y, r)
        if rgb:
            sampled[(ci, ri)] = {'rgb': rgb, 'n_px': n, 'detected': det}

    # self-calibrate orientation: lightest column = value 8, most saturated row = chroma 8
    def _mean_L(idx, is_col):
        v = [ _rgb_to_lab(d['rgb'])[0] for (a_, b_), d in sampled.items()
              if (a_ if is_col else b_) == idx ]
        return float(np.mean(v)) if v else float('nan')
    def _mean_C(idx, is_col):
        v = [ float(np.hypot(*_rgb_to_lab(d['rgb'])[1:])) for (a_, b_), d in sampled.items()
              if (a_ if is_col else b_) == idx ]
        return float(np.mean(v)) if v else float('nan')

    # x axis carries VALUE when it has 7 columns
    x_is_value = (nxc == len(VALUES))
    n_cols, n_rows = (len(VALUES), len(CHROMAS)) if x_is_value else (len(CHROMAS), len(VALUES))
    col_metric = [_mean_L(i, True) for i in range(n_cols)]
    row_metric = [_mean_C(i, False) for i in range(n_rows)]
    # value 8 = lightest end; chroma 8 = most saturated end
    v_order = list(VALUES) if col_metric[0] >= col_metric[-1] else list(reversed(VALUES))
    c_order = list(CHROMAS) if row_metric[-1] >= row_metric[0] else list(reversed(CHROMAS))

    chips, mismatches = [], []
    for (ci, ri), d in sampled.items():
        val = v_order[ci] if x_is_value else c_order[ri]
        chr_ = c_order[ri] if x_is_value else v_order[ci]
        expected = PRESENT.get((val, chr_))
        if expected is False:
            mismatches.append((val, chr_))
            continue
        chips.append({'value': val, 'chroma': chr_,
                      'rgb': list(d['rgb']), 'n_px': d['n_px'], 'detected': d['detected'],
                      'x': cells[(ci, ri)][0], 'y': cells[(ci, ri)][1], 'r': cells[(ci, ri)][2]})
    return {'rect': rect, 'cells': cells, 'chips': chips, 'n_holes': len(holes),
            'axes': axes, 'x_is_value': x_is_value, 'ok': True,
            'mismatches': mismatches, 'detected': sum(1 for c in chips if c['detected'])}


# ---------------------------------------------------------------- CLI
def resolve_photo(root, path):
    """Map an on-disk path ("Folder, notes__<filename>") back to the annotation key."""
    man = list(csv.DictReader(open(os.path.join(root, 'data', 'manifest.csv'))))
    want = os.path.normpath(os.path.join(root, path))
    for row in man:
        for col in ('local_path', 'display_path'):
            p = row.get(col) or ''
            if p and os.path.normpath(os.path.join(root, p)) == want:
                return row['filename']
    return os.path.basename(path)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('photo')
    ap.add_argument('out', nargs='?', default=None)
    a = ap.parse_args()
    root = os.path.join(HERE, '..')
    ann = json.load(open(os.path.join(root, 'data', 'annotations.json')))
    match = resolve_photo(root, a.photo)
    quad = ann[match]['rois']['Munsell 7.5 YR']['pts']
    r = analyse(a.photo, quad)
    print(f'photo: {match}')
    print(f'holes found: {r["n_holes"]}   chips: {len(r["chips"])} of {N_CHIPS}   '
          f'(detector saw {r.get("detected", 0)} of them; rest filled from the lattice)')
    if r.get('mismatches'):
        print('  cells that fell outside the known chart layout:', r['mismatches'])
    for ch in sorted(r['chips'], key=lambda x: (-x['value'], x['chroma'])):
        lab = _rgb_to_lab(ch['rgb'])
        print(f'  7.5YR {ch["value"]:>4}/{ch["chroma"]}  rgb={tuple(int(v) for v in ch["rgb"])} '
              f' L*={lab[0]:5.1f} C*={np.hypot(*lab[1:]):5.1f}  n={ch["n_px"]}'
              f'{"" if ch["detected"] else "   (lattice)"}')
    if a.out:
        from PIL import Image, ImageDraw
        im = r['rect'].copy()
        d = ImageDraw.Draw(im)
        for ch in r['chips']:
            x, y, rad = ch['x'], ch['y'], ch['r']
            d.ellipse([x - rad, y - rad, x + rad, y + rad],
                      outline=(255, 0, 0) if ch['detected'] else (0, 120, 255), width=3)
            d.text((x - 24, y - 24), f'{ch["value"]}/{ch["chroma"]}',
                   fill=(255, 0, 0) if ch['detected'] else (0, 120, 255))
        im.save(a.out)
        print('wrote', a.out)