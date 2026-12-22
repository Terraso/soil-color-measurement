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
Compare the PRODUCTION vs CANDIDATE soil-color algorithm across multiple
reference cards (Yellow Postit, Grey Card, WhiBal Card), on every wet/dry soil ROI.

  PRODUCTION (colorDetection.ts on main): near-white filter -> median-cut(5)
      -> most-populous (modal) cluster.  [dominantColor]
  CANDIDATE (#3402, Johannes): median-cut(5) -> drop darkest cluster (shadow)
      -> pixel-weighted mean of the rest.

For each (soil ROI x reference card), both algorithms apply the same linear-light
per-channel WB gain toward that card's ideal, convert to Munsell, and score dE00
against the ground-truth Munsell chip.

Reference ideals (from roi_types.json):
  Yellow Postit -> 247.6,237,173.3
  Grey Card (18% Gray) -> 118,118,118
  WhiBal Card (WhiBal Gray) -> 210,210,210

Usage: .venv/bin/python run_eval.py  -> writes results.csv
"""
import csv
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw
import pillow_heif
from mediancut import dominant_srgb
pillow_heif.register_heif_opener()
import colour

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(DATA, 'manifest.csv')

# Authoritative filename parser (see "Tagging rules" sheet). The filename -- not the
# spreadsheet's free-text columns -- encodes lighting, soil moisture present, and which
# reference cards are in frame.
from parse_filename import parse_filename
ANNOTATIONS = os.path.join(DATA, 'annotations.json')
ROI_TYPES = os.path.join(DATA, 'roi_types.json')
RESULTS = os.path.join(OUT, 'results.csv')
SOIL_COLORS_TS = os.path.join(DATA, 'reference', 'soilColors.ts')
THRESHOLD = 5.0

# reference cards to consider: label -> roi-type name
REF_CARDS = {
    'Postit': 'Yellow Postit',
    'Grey Card': '18% Gray',
    'WhiBal Card': 'WhiBal (Gray)',
    'SpyderChecker': 'SpyderChecker24',
    'Printer paper': 'Printer paper',
}
# ref_label -> the card name the filename "ref" code uses (see parse_filename).
REF_LABEL_TO_FILECARD = {
    'Postit': 'Yellow Postit',
    'Grey Card': '18% Gray',
    'WhiBal Card': 'WhiBal',
    'SpyderChecker': 'SpyderChecker',
    'Printer paper': 'Printer paper',
}

# --------------------------------------------------------------- color math
def srgb_to_linear(c):
    c = np.asarray(c, dtype=float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055) * 255

def rgb_to_lab(rgb):
    return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.asarray(rgb, float) / 255.0))

C_xy, D65_xy = np.array([0.3101, 0.3162]), np.array([0.3127, 0.3290])

def munsell_to_lab(spec):
    spec = (spec or '').strip()
    if spec[:1] in ('N', 'n'):
        spec = 'N' + spec[1:].lstrip()   # colour-science wants "N{value}/" (no space) for neutrals
    XYZ_C = colour.xyY_to_XYZ(colour.munsell_colour_to_xyY(spec))
    XYZ_D65 = colour.chromatic_adaptation(XYZ_C, colour.xy_to_XYZ(C_xy), colour.xy_to_XYZ(D65_xy))
    return colour.XYZ_to_Lab(XYZ_D65)

def _fetch_sheet_csv(gid):
    import io, urllib.request
    url = f'https://docs.google.com/spreadsheets/d/1ZPWkFrfZXwJEfxddM2SUPlkckDcdFlTB3LLVNSjiJ6g/export?format=csv&gid={gid}'
    txt = urllib.request.urlopen(url, timeout=30).read().decode('utf-8')
    return list(csv.reader(io.StringIO(txt)))

SPECTRO_RAW_GID = '636496465'   # "Spectro Raw" tab: per-reading L*a*b* + per-sample means

def load_spectro_lab():
    """(sample_id, state) -> {'lab': (L*,a*,b*), 'munsell': rounded spec or ''}
    straight from the spectrometer's own L*a*b* in the Sheet's "Spectro Raw" tab.
    Using these directly means the spectro truth needs ZERO colour-space conversions."""
    try:
        txt = _fetch_sheet_csv(SPECTRO_RAW_GID)
    except Exception:
        return {}
    out, readings = {}, {}
    for row in txt[1:]:
        row = (row + [''] * 16)[:16]
        # left block: Sample | Reading | State | L* | a* | b*
        sid, st, L, a, b = row[0].strip(), row[2].strip(), row[3].strip(), row[4].strip(), row[5].strip()
        if sid and st and L and a and b:
            try:
                readings.setdefault((sid, st), []).append((float(L), float(a), float(b)))
            except ValueError:
                pass
        # right block: Sample | Wet/Dry | Mean L* | Mean a* | Mean b* | Munsell (Rounded)
        sid2, st2, mL, ma, mb, mun = row[8].strip(), row[9].strip(), row[10].strip(), row[11].strip(), row[12].strip(), row[15].strip()
        if sid2 and st2 and mL and ma and mb:
            try:
                out[(sid2, st2)] = {'lab': (float(mL), float(ma), float(mb)), 'munsell': mun}
            except ValueError:
                pass
    for k, vals in readings.items():        # fallback: average the readings
        if k not in out and vals:
            out[k] = {'lab': (float(np.mean([v[0] for v in vals])),
                              float(np.mean([v[1] for v in vals])),
                              float(np.mean([v[2] for v in vals]))), 'munsell': ''}
    return out

def validate_munsell_lab():
    """Check the Munsell->Lab conversion against the ASTM D1535 value->Y relation for
    neutrals (published renotation): Y = polynomial(V), L* = 116*Y^(1/3)-16."""
    def astm_L(V):
        Y = (1.2219*V - 0.23111*V**2 + 0.23951*V**3 - 0.021009*V**4 + 0.0008404*V**5) / 100.0
        return 116*Y**(1/3) - 16 if Y > 0.008856 else 903.3*Y
    worst = 0.0; ok = 0
    for V in (2, 2.5, 3, 4, 5, 6, 7, 8):
        try:
            lab = munsell_to_lab(f'N {V}/')
            worst = max(worst, abs(float(lab[0]) - astm_L(V))); ok += 1
        except Exception:
            pass
    print(f'Munsell->Lab validation (neutrals vs ASTM D1535): {ok} chips checked, worst L* error = {worst:.2f}')
    return worst

def roi_variants(rois, ref_type):
    """All ROIs of one reference-card type: the base key plus any 'Type #N' duplicates.
    (The annotation tool allows several ROIs of the same card — e.g. one in sun, one in shade.)"""
    out = []
    base = rois.get(ref_type)
    if isinstance(base, dict):
        out.append((ref_type, base))
    for k in sorted(rois):
        if k.startswith(ref_type + ' #') and isinstance(rois[k], dict):
            out.append((k, rois[k]))
    return out

def _same_light_ref(rois, ref_type, light):
    """Prefer a same-light variant of a reference ROI (for e.g. the WhiBal white patch);
    fall back to the first available so legacy single-ROI photos behave exactly as before."""
    cands = roi_variants(rois, ref_type)
    for _k, r in cands:
        if (r.get('light') or None) == (light or None):
            return r
    return cands[0][1] if cands else None

def _ref_targets(rois):
    """(ref_label, ref_type, ref_key, ref_roi) for every reference ROI in the photo."""
    for ref_label, ref_type in REF_CARDS.items():
        for ref_key, ref_roi in roi_variants(rois, ref_type):
            yield ref_label, ref_type, ref_key, ref_roi

def munsell_to_lab_safe(spec):
    if not spec:
        return None
    try:
        return np.asarray(munsell_to_lab(spec), float)
    except Exception:
        return None

def rgb_to_munsell(rgb):
    """sRGB -> Munsell via Lab, so forward and backward conversions share one path
    (the old version fed D65 xyY into an illuminant-C Munsell function -> ~+2.7 hue drift)."""
    try:
        return lab_to_munsell(rgb_to_lab(rgb))
    except Exception:
        return f'N {max(0.0,min(10.0,rgb_to_lab(rgb)[0]/10.0)):.1f}/'

def deltaE00(a, b):
    return float(colour.delta_E(np.asarray(a), np.asarray(b), method='CIE 2000'))

def luminance(rgb):
    r, g, b = [v / 255.0 for v in rgb]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def normalize_munsell(s):
    """Normalize a Munsell spec to 'HUE VALUE/CHROMA' (space after hue). The sheet
    stores '10YR5/2' but the munsell parser (snap_batch) needs '10YR 5/2'."""
    s = (s or '').strip()
    m = re.match(r'^(\d+(?:\.\d+)?(?:R|YR|Y|GY|G|BG|B|PB|RP|P))([\d.]+)[_/](\d+)$', s)
    return f'{m.group(1)} {m.group(2)}/{m.group(3)}' if m else s

def roi_exposure(px):
    """Exposure of an ROI's pixels: hard-clip fraction + mean luminance. Over-exposure
    = the ROI clips (saturated -> color lost) or is washed very bright. Measured on the
    ROI itself (the whole-image exposure does NOT predict soil exposure)."""
    if px is None or len(px) == 0:
        return {'clip': None, 'lum': None}
    a = np.asarray(px, float)
    return {
        'clip': float(np.mean(a.max(axis=1) >= 254)),
        'lum': float(np.mean(0.2126*a[:, 0] + 0.7152*a[:, 1] + 0.0722*a[:, 2])),
    }

def roi_blur(arr, pts):
    """Variance of the Laplacian over the ROI's grayscale patch (higher = sharper).
    NOTE: confounded with soil texture (smooth clay looks 'blurry' even when in focus),
    so it is measured + reported but deliberately NOT used in the capture-damage gate."""
    import cv2
    from PIL import Image, ImageDraw
    H, W = arr.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    m = np.asarray(mask) > 0
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    gray = cv2.cvtColor(arr[y0:y1, x0:x1].astype('uint8'), cv2.COLOR_RGB2GRAY)  # crop only
    mm = m[y0:y1, x0:x1]
    if gray.size == 0 or mm.sum() < 50:
        return None
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mm].var())

def frame_clip_frac(arr):
    """Fraction of the WHOLE frame that is hard-clipped (blown highlights/sky)."""
    a = np.asarray(arr).astype('uint8')
    return float(np.mean(a.max(axis=2) >= 254))

# Capture-damage gate: exclude from bias-correction *fitting* measurements whose colour
# is unrecoverable (blown highlights). Non-circular: clipping is measurable without the
# true soil colour. Inherently-hard-but-valid soils (very bright/dark) are NOT gated —
# that is exactly what the correction is for. thresholds chosen on physical grounds
# (>=2% of soil pixels hard-clipped = measurable colour loss), validated held-out.
CLIP_SOIL_GATE = 0.02
CLIP_FRAME_GATE = 0.03

def capture_damaged(soil_clip, frame_clip):
    sc = soil_clip or 0.0
    fc = frame_clip or 0.0
    return (sc >= CLIP_SOIL_GATE) or (fc >= CLIP_FRAME_GATE)

# ------------------------------------------------------- pixels within a quad
def load_srgb_array(path):
    return np.asarray(Image.open(path).convert('RGB'))

def scale_pts(pts, from_size, to_size):
    """Scale ROI coords from one image's pixel space to another's."""
    fw, fh = from_size; tw, th = to_size
    sx = tw / fw if fw else 1; sy = th / fh if fh else 1
    return [{'x': p['x']*sx, 'y': p['y']*sy} for p in pts]

def extract_pixels_from(arr, pts):
    H, W = arr.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    m = np.asarray(mask) > 0
    px = arr[m].astype(float)
    keep = ~((px[:,0] > 250) & (px[:,1] > 250) & (px[:,2] > 250))  # near-white filter
    return px[keep]

def extract_pixels(path, pts):
    return extract_pixels_from(load_srgb_array(path), pts)

# --------------------------------------------------------------- reductions
def reduce_production(px):
    """App-faithful reduction: the app's `dominantColor` (MedianCut.cpp, PR #3402) —
    median-cut(5) -> centroid of the largest vbox = the dominant / most-common colour
    in the ROI. Replaces the earlier PIL MEDIANCUT approximation (which diverged from
    the app by ~7 dE00)."""
    if len(px) == 0:
        return None
    return dominant_srgb(px)

def reduce_candidate(px):
    if len(px) == 0:
        return None
    try:
        q = Image.fromarray(px.astype('uint8').reshape(1, -1, 3)).quantize(colors=5, method=Image.MEDIANCUT)
        pal = q.getpalette()[:15]
        cols = [tuple(pal[i*3:i*3+3]) for i in range(5)]
        counts = sorted(q.getcolors(), reverse=True)
        clusters = [(cols[idx], cnt) for cnt, idx in counts]
    except Exception:
        clusters = [(tuple(int(v) for v in px.mean(axis=0)), len(px))]
    if len(clusters) > 1:
        clusters = sorted(clusters, key=lambda c: luminance(c[0]))[1:]
    w = np.array([c[1] for c in clusters], float)
    rgbs = np.array([c[0] for c in clusters], float)
    return tuple(float(v) for v in (rgbs * w[:, None]).sum(axis=0) / w.sum())

def reduce_candidate_mean(px):
    """Candidate reduction for self-calibrating references (SpyderChecker): plain mean
    over all pixels, no dark-cluster drop. After the Spyder's 24-patch correction the
    color cast is already fixed, so dark pixels are real soil, not shadow -- dropping the
    darkest cluster throws away signal and hurts (measured: plain mean 8.64 vs drop 9.13
    dE00 on the Spyder, while drop-darkest still helps the neutral cards)."""
    if len(px) == 0:
        return None
    return tuple(float(v) for v in px.mean(axis=0))

def correct(soil_rgb, ref_rgb, ideal):
    if soil_rgb is None or ref_rgb is None:
        return soil_rgb
    gain = srgb_to_linear(ideal) / srgb_to_linear(ref_rgb)
    return tuple(float(v) for v in linear_to_srgb(gain * srgb_to_linear(soil_rgb)))

def correct_gain_pairs(soil_rgb, pairs):
    """Alternate WB: least-squares per-channel gain in linear light over several NEUTRAL
    (meas, ideal) anchors (e.g. WhiBal grey + white). More than one anchor averages out
    each patch's noise / exposure error. (A 3rd near-black anchor adds nothing: its linear
    values are tiny so it barely moves the fit -- measured.)"""
    if soil_rgb is None or not pairs:
        return soil_rgb
    num = np.zeros(3); den = np.zeros(3)
    for meas, ideal in pairs:
        if meas is None or ideal is None:
            continue
        m = srgb_to_linear(np.asarray(meas, float)); i = srgb_to_linear(np.asarray(ideal, float))
        num += m * i; den += m * m
    g = np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)
    return tuple(float(v) for v in linear_to_srgb(g * srgb_to_linear(np.asarray(soil_rgb, float))))

def lab_to_rgb_float(lab):
    """Lab -> sRGB 0..255 as floats. DISPLAY ONLY — the science never round-trips through
    sRGB (8-bit quantisation + gamut clipping is one of the drift sources)."""
    xyz = colour.Lab_to_XYZ(np.asarray(lab, float))
    return np.nan_to_num(colour.XYZ_to_sRGB(xyz) * 255.0)

def lab_to_rgb(lab):
    return tuple(int(round(max(0.0, min(255.0, v)))) for v in lab_to_rgb_float(lab))

def lab_to_munsell(lab):
    """Lab(D65) -> Munsell. The exact inverse of munsell_to_lab: adapt D65 -> illuminant C
    FIRST (the Munsell renotation is defined under C), then read the Munsell from xyY.

    The renotation is only tabulated for chroma 2..50, and xyY_to_munsell_colour RAISES
    outside that band -- a near-neutral soil (measured chroma 1.81) used to abort the whole
    run here. Below chroma 2 the chip is neutral by definition (N value/), so say so;
    above 50 clamp the chroma; anything else unexpected degrades to neutral instead of
    raising. This value is a display string only -- no score depends on it."""
    lab = np.asarray(lab, float)
    V = max(0.0, min(10.0, float(lab[0]) / 10.0)) if lab.size else 0.0
    neutral = f'N {V:.1f}/'
    if lab.size != 3 or not np.isfinite(lab).all():
        return neutral
    a, b = float(lab[1]), float(lab[2])
    C = float(np.hypot(a, b))
    if C < 2.0:                      # renotation starts at chroma 2 -> neutral
        return neutral
    if C > 49.0:                     # renotation ends at chroma 50
        a, b = a * 49.0 / C, b * 49.0 / C
    try:
        xyz_d65 = colour.Lab_to_XYZ((float(lab[0]), a, b))
        xyz_c = colour.chromatic_adaptation(xyz_d65, colour.xy_to_XYZ(D65_xy), colour.xy_to_XYZ(C_xy))
        return str(colour.xyY_to_munsell_colour(colour.XYZ_to_xyY(xyz_c)))
    except Exception:
        return neutral

REF_COND = ['WhiBal Card', 'Grey Card', 'SpyderChecker', 'Printer paper']  # Postit = base level

def _bias_feat(v, state, source, ref):
    """Non-linear (quadratic in Lab -> targets value compression) + condition
    (state / source / reference) features for the measured->true map."""
    L, a, b = [float(x) for x in v]
    base = [L, a, b, L*L, a*a, b*b, L*a, L*b, a*b, 1.0]
    cond = [1.0 if state == 'Dry' else 0.0, 1.0 if source == 'raw' else 0.0]
    cond += [1.0 if ref == x else 0.0 for x in REF_COND]
    return np.array(base + cond)

def fit_bias(pairs):
    """Non-linear + condition-aware measuredLab -> trueLab map.
    pairs = [(measured_lab, true_lab, state, source, ref)]."""
    X = np.array([_bias_feat(ml, s, sr, rf) for ml, tl, s, sr, rf in pairs])
    Y = np.array([tl for ml, tl, s, sr, rf in pairs])
    W, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return W

def apply_bias(W, ml, state, source, ref):
    return _bias_feat(ml, state, source, ref) @ W

# --------------------------------------- SpyderChecker 24-patch correction
# Reference RGBs for the Datacolor SpyderCheckr 24 (from the LUT-maker notebook),
# row-major, 4 rows x 6 columns.
SPYDER_REF = [
    [98, 187, 166], [126, 125, 174], [82, 106, 60], [87, 120, 155], [197, 145, 125], [112, 76, 60],
    [222, 118, 32], [58, 89, 160], [195, 79, 95], [83, 58, 106], [157, 188, 54], [238, 158, 25],
    [0, 127, 159], [192, 75, 145], [245, 205, 0], [186, 26, 51], [57, 146, 64], [25, 55, 135],
    [249, 242, 238], [202, 198, 195], [161, 157, 154], [122, 118, 116], [80, 80, 78], [43, 41, 43],
]

def _grid_from(card, rows, cols):
    H, W = card.shape[:2]
    inset = 0.125
    g = np.zeros((rows, cols, 3), dtype=int)
    for r in range(rows):
        for c in range(cols):
            cs, ce = c*W/cols, (c+1)*W/cols
            rs, re = r*H/rows, (r+1)*H/rows
            ci, cj = int(cs + inset*(ce-cs)), int(ce - inset*(ce-cs))
            ri, rj = int(rs + inset*(re-rs)), int(re - inset*(re-rs))
            cell = card[ri:rj, ci:cj].reshape(-1, 3)
            if len(cell) == 0:
                continue
            # mean sampling (the notebook's peak/mode overfits; mean generalizes better)
            g[r, c] = cell.mean(axis=0)
    return g

def _fit_residual(grid):
    """RMS residual of the per-channel linear fit measured->reference; lower = better
    match, so this is the objective for choosing the correct patch orientation."""
    m = grid.reshape(-1, 3).astype(float)
    r = np.asarray(SPYDER_REF, float).reshape(-1, 3)
    resid = 0.0
    for ch in range(3):
        coef = np.polyfit(m[:, ch], r[:, ch], 1)
        p = np.polyval(coef, m[:, ch])
        resid += float(np.sum((r[:, ch] - p) ** 2))
    return resid

def _orient_grid(card):
    """Try reading the card as 4x6 and 6x4, each in 4 orientations (identity/180/
    flipH/flipV), and return the 4x6 grid that best matches the SpyderCheckr
    reference. This makes the patch->color mapping robust to card rotation/flip."""
    bases = [_grid_from(card, 4, 6),
             np.transpose(_grid_from(card, 6, 4), (1, 0, 2))]
    transforms = [lambda g: g,
                  lambda g: np.rot90(g, 2),
                  lambda g: np.fliplr(g),
                  lambda g: np.flipud(g)]
    best, best_res = None, float('inf')
    for base in bases:
        for t in transforms:
            g = np.ascontiguousarray(t(base))
            res = _fit_residual(g)
            if res < best_res:
                best_res, best = res, g
    return best

def _warp_card(arr, pts):
    """Perspective-warp the 4-corner ROI (quad) to a rectangle so the card's patches
    line up as a clean grid. Rectangle keeps the card's proportions (6:4 landscape
    or 4:6 portrait) to avoid distorting the patches."""
    import cv2
    quad = np.float32([(p['x'], p['y']) for p in pts])  # TL,TR,BR,BL
    w = (np.linalg.norm(quad[1]-quad[0]) + np.linalg.norm(quad[2]-quad[3])) / 2
    h = (np.linalg.norm(quad[3]-quad[0]) + np.linalg.norm(quad[2]-quad[1])) / 2
    if w >= h:
        W, H = 600, int(round(600 * h / w)) if w else 400
    else:
        H, W = 600, int(round(600 * w / h)) if h else 400
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(arr, M, (W, H))

def sample_spyder(arr, pts):
    """Warp the ROI to a rectangle, auto-orient the 4x6 patch grid against the
    SpyderCheckr reference, and return the 24 measured (peak) RGB values.
    `arr` is an HxWx3 sRGB array (POST or decoded RAW)."""
    try:
        card = _warp_card(arr, pts)
    except Exception:
        return None
    if card is None or card.size == 0:
        return None
    grid = _orient_grid(card)
    if grid is None:
        return None
    return grid.reshape(-1, 3).tolist()

def fit_spyder(measured):
    """Per-channel 1st-degree polyfit mapping measured -> reference (notebook step 5).
    Returns (a, b) per channel so ref ~= a*measured + b."""
    m = np.asarray(measured, float); r = np.asarray(SPYDER_REF, float)
    a, b = [], []
    for ch in range(3):
        coef = np.polyfit(m[:, ch], r[:, ch], 1)
        a.append(coef[0]); b.append(coef[1])
    return np.array(a), np.array(b)

def apply_spyder(px, a, b):
    """Apply the per-channel linear correction to a Nx3 pixel array."""
    out = np.asarray(px, float) * a + b
    return np.clip(out, 0, 255)

# --- notebook Step 6: cross-channel (multilinear) fit, corrects hue shifts ---
def _ml_features(x):
    """Multilinear terms the notebook's polyfit3d builds: 1, r, g, b, rg, rb, gb, rgb."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return np.column_stack([np.ones(len(x)), r, g, b, r*g, r*b, g*b, r*g*b])

def fit_spyder_multivariate(measured):
    """Step 6: fit a cross-channel mapping measured->reference (each output channel a
    function of all of R,G,B). Uses only the 24 real patches — the notebook's RGB-cube
    corner augmentation was tested and *hurt* soil accuracy (over-regularized)."""
    m = np.asarray(measured, float)
    ref = np.asarray(SPYDER_REF, float)
    X = _ml_features(m / 255.0)
    coef, *_ = np.linalg.lstsq(X, ref / 255.0, rcond=None)  # (8,3)
    return coef

def apply_spyder_multivariate(px, coef):
    x = np.asarray(px, float) / 255.0
    return np.clip((_ml_features(x) @ coef) * 255.0, 0, 255)

# --------------------------------------------------------- RAW (DNG) decoding
def decode_raw_srgb(path):
    """Decode a DNG the way the app's RAW pipeline does (PR #3402 DngPipeline.cpp):
    bilinear demosaic + black-level + camera white balance + color-matrix.

    The app outputs *linear* sRGB; here we linearize then re-encode to sRGB so the
    algorithm (whose reference ideals are sRGB-calibrated) sees the same space as the
    POST path. rawpy approximates the app's C++ pipeline but is not byte-identical:
    its black-level handling and DNG color-matrix application differ slightly, so
    treat RAW numbers as close-but-not-exact vs. the app's decoder.
    Returns an HxWx3 uint8 sRGB array, or None."""
    try:
        import rawpy
        with rawpy.imread(path) as raw:
            # LINEAR = bilinear demosaic, matching the app (rawpy default is AHD)
            linear = raw.postprocess(
                demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                use_camera_wb=True,
                output_bps=16,
                no_auto_bright=False,
                gamma=(1, 1),                      # linear-light, as the app outputs
                output_color=rawpy.ColorSpace.sRGB,
            )
        # re-encode linear -> sRGB so the sRGB-calibrated algorithm is consistent
        lin = linear.astype(np.float64) / 65535.0
        srgb = linear_to_srgb(lin)                 # [0,255]
        return np.clip(srgb, 0, 255).astype(np.uint8)
    except Exception:
        return None

# ------------------------------------------------- POST <-> RAW pairing
def parse_capture(fn):
    """'10YR5/2-001-POST-iOS-Cloudy-...' -> (id, os, condition)."""
    m = re.search(r'-(\d{3})-(?:RAW|POST)-([A-Za-z]+)-([A-Za-z]+?)(?:-ref|-dry|-wet|\.)', fn)
    if m:
        return m.group(1), m.group(2).lower(), m.group(3).lower()
    m2 = re.search(r'-(\d{3})-', fn)
    return (m2.group(1) if m2 else ''), '', ''

def build_dng_lookup(manifest):
    """(id, os, condition) -> local_path, plus fallbacks keyed by (id, os) and (id)."""
    exact, by_os, by_id = {}, {}, {}
    for r in manifest.values():
        if not r['filename'].lower().endswith('.dng') or not r.get('local_path'):
            continue
        p = os.path.join(ROOT, r['local_path'])
        sid, osc, cond = parse_capture(r['filename'])
        if not os.path.exists(p):
            continue
        exact[(sid, osc, cond)] = p
        by_os.setdefault((sid, osc), p)
        by_id.setdefault(sid, p)
    return exact, by_os, by_id

def find_dng(lookup, key, filename):
    exact, by_os, by_id = lookup
    sid, osc, cond = parse_capture(filename)
    return exact.get((sid, osc, cond)) or by_os.get((sid, osc)) or by_id.get(sid)

# --------------------------------------------- valid-soil-color palette (snap)
def load_soil_colors():
    txt = open(SOIL_COLORS_TS).read()
    body = txt.split('export const SOIL_COLORS', 1)[1]
    body = body[body.index('{'): body.rindex('}') + 1]
    body = re.sub(r'([A-Za-z]+)\s*:', r'"\1":', body)
    body = re.sub(r',(\s*[}\]])', r'\1', body)
    data = json.loads(body)
    specs = []
    for hue, entries in data.items():
        for substep, value_chromas in entries:
            for value, chromas in value_chromas:
                for chroma in chromas:
                    specs.append(f'N {value}/' if hue == 'N' else f'{substep}{hue} {value}/{chroma}')
    return specs

# Precompute palette LAB once (munsell_to_lab is expensive; ~436 chips).
_PALETTE_LAB = None
def palette_lab(specs):
    global _PALETTE_LAB
    if _PALETTE_LAB is None:
        _PALETTE_LAB = [(s, munsell_to_lab(s)) for s in specs]
    return _PALETTE_LAB

def nearest_valid(target_lab, specs):
    """Nearest book chip to a corrected LAB (no RGB hop — the palette is already in Lab).
    Returns (chip_spec, deltaE00_to_chip, chip_lab)."""
    best, best_de, best_lab = None, 1e9, None
    for s, lab in palette_lab(specs):
        de = deltaE00(target_lab, lab)
        if de < best_de:
            best, best_de, best_lab = s, de, lab
    return best, best_de, best_lab

# --------------------------------------------------------------------- main
def main():
    validate_munsell_lab()
    manifest = {r['filename']: r for r in csv.DictReader(open(MANIFEST))}
    try:
        sun = json.load(open(os.path.join(DATA, 'sun_angles.json')))   # filename -> solar elevation (deg)
    except Exception:
        sun = {}
    types = {t['name']: t for t in json.load(open(ROI_TYPES))}
    if not os.path.exists(ANNOTATIONS):
        print(f'No {ANNOTATIONS} yet.')
        return
    annotations = json.load(open(ANNOTATIONS))
    reduce = {'production': reduce_production, 'candidate': reduce_candidate}

    # Per-sample state-specific truth map: sample_id -> {'Dry': munsell, 'Wet': munsell}.
    # Built from single-sample manifest rows (a multi-sample row's id is a joined list, so
    # its samples' truths come from those samples' own single-sample rows).
    spectro_lab = load_spectro_lab()
    print(f'spectro L*a*b* loaded for {len(spectro_lab)} sample+state cells')
    sample_truth = {}
    for r in manifest.values():
        sid = r.get('id', '')
        if re.match(r'^\d{3}$', sid):
            cell = lambda st, bs, ss: {'book': r.get(bs, '') or '', 'spectro': r.get(ss, '') or '',
                                        'spectro_lab': spectro_lab.get((sid, st), {}).get('lab'),
                                        'spectro_mun': spectro_lab.get((sid, st), {}).get('munsell', '')}
            sample_truth[sid] = {'Dry': cell('Dry', 'munsell_dry', 'munsell_spectro_dry'),
                                 'Wet': cell('Wet', 'munsell_wet', 'munsell_spectro_wet')}

    # Truth noise floor = book-vs-spectro disagreement (irreducible uncertainty in the ground
    # truth). Reported beside accuracy: an improvement smaller than this can't be distinguished
    # from truth wobble. Largest disagreements are a QC list to review.
    _noise = []
    for _sid, _states in sample_truth.items():
        for _stt, _st in _states.items():
            _b = _st.get('book', '')
            _s = _st.get('spectro', '')
            if _b and (_s or _st.get('spectro_lab')):
                try:
                    _tb = munsell_to_lab(normalize_munsell(_b))
                    _ts = _st['spectro_lab'] if _st.get('spectro_lab') else munsell_to_lab(normalize_munsell(_s))
                    _d = deltaE00(_tb, np.asarray(_ts, float))
                    _noise.append((_d, _sid, _stt, _b, _s or '(raw L*a*b*)'))
                except Exception:
                    pass
    if _noise:
        _noise.sort(reverse=True)
        _arr = [d for d, _, _, _, _ in _noise]
        print(f'\nTRUTH NOISE FLOOR (book-vs-spectro dE00): n={len(_arr)}  mean={float(np.mean(_arr)):.2f}  '
              f'median={float(np.median(_arr)):.2f}  max={max(_arr):.2f}')
        print('  largest disagreements (QC \u2014 review these truths):')
        for _d, _sid, _stt, _b, _s in _noise[:15]:
            print(f'    dE00={_d:6.2f}  {_sid} {_stt}:  book={_b}   spectro={_s}')
        json.dump([{'dE00': d, 'id': sid, 'state': stt, 'book': b, 'spectro': s} for d, sid, stt, b, s in _noise],
                  open(os.path.join(OUT, 'truth_noise.json'), 'w'))

    rows, pending = [], []
    dng_lookup = build_dng_lookup(manifest)
    for filename, ann in annotations.items():
        m = manifest.get(filename)
        if not m or not m.get('local_path'):
            continue
        if 'samsung' in (m.get('device') or '').lower():
            continue   # Samsung A24 excluded from tuning + eval (printed grey card + WhatsApp compression -> unreliable)
        post_path = os.path.join(ROOT, m['local_path'])
        if not os.path.exists(post_path):
            continue
        rois = ann.get('rois', {})
        fn_meta = parse_filename(filename)
        # Multi-sample ROI model: each soil ROI carries {sample, state, light}. Truth is
        # state-specific (Dry -> munsell_dry, Wet -> munsell_wet) from the per-sample map.
        # NO generic fallback: a blank/incomplete state, or a state with no recorded truth,
        # is left unscored (we don't guess a state — dry and wet differ). This also handles
        # legacy single-sample "Dry soil"/"Wet soil" ROIs (pre-migration).
        soil_targets = []
        for rk, rv in rois.items():
            if not isinstance(rv, dict):
                continue
            if rv.get('role') == 'soil':
                sample, state, light = rv.get('sample'), rv.get('state'), rv.get('light')
            elif rk in ('Dry soil', 'Wet soil'):      # legacy ROI (not yet migrated)
                sample = (fn_meta.get('samples') or [None])[0]
                state = 'Dry' if rk == 'Dry soil' else 'Wet'
                light = {'Direct': 'Direct', 'Shade': 'Shade'}.get(fn_meta.get('light_type'))
            else:
                continue
            if not state:                              # incomplete tagging -> unscored
                continue
            _st = sample_truth.get(sample, {}).get(state) or {}
            _tb = normalize_munsell(_st.get('book') or '')
            _ts = normalize_munsell(_st.get('spectro') or _st.get('spectro_mun') or '')
            _tb = _tb if (_tb and '---' not in _tb) else ''
            _ts = _ts if (_ts and '---' not in _ts) else ''
            t = _ts or _tb                             # tuning truth: spectro-primary, book-fallback
            if not t:
                continue                               # no truth for sample+state -> unscored
            lab_book = munsell_to_lab_safe(_tb)
            lab_sp = np.asarray(_st['spectro_lab'], float) if _st.get('spectro_lab') else munsell_to_lab_safe(_ts)
            lab_tune = lab_sp if lab_sp is not None else lab_book
            if lab_tune is None:
                continue                               # truth not convertible -> unscored
            soil_targets.append((rk, rv, sample, state, light, t, _tb, _ts, lab_tune, lab_book, lab_sp))
        if not soil_targets:
            continue
        post_arr = load_srgb_array(post_path) if not post_path.lower().endswith('.dng') else None
        if post_arr is None:
            # DNG-only sample (no baked JPEG/HEIC): decode via rawpy. The display copy
            # was made with the same decode, so ROI coords map 1:1. These are RAW-only.
            arr = decode_raw_srgb(post_path)
            if arr is None:
                continue
            post_size = (arr.shape[1], arr.shape[0])
            sources = [('raw', arr, post_size)]
            dng_path = None
        else:
            post_size = (post_arr.shape[1], post_arr.shape[0])
            # A POST capture is measured ONLY via the post pipeline. Previously we also
            # paired it with a "DNG counterpart" (find_dng) and scored that as 'raw'
            # using the POST photo's ROI coords. But RAW and POST are SEPARATE captures
            # (different framing), so those ROIs landed on the wrong region of the DNG
            # and produced garbage (e.g. 255,255,255). Each capture now scores only
            # through its own pipeline: DNG -> raw, HEIC/JPG -> post.
            sources = [('post', post_arr, post_size)]

        for source, img_arr, size in sources:
            sc = (lambda p: scale_pts(p, post_size, size)) if source == 'raw' else (lambda p: p)
            _fclip = frame_clip_frac(img_arr)   # once per image (full-frame op)
            for soil_key, sroi, sample, state_label, roi_light, truth, truth_bk, truth_sp, lab_tune, lab_book, lab_sp in soil_targets:
                soil_pts = sc(sroi['pts'])
                soil_px = extract_pixels_from(img_arr, soil_pts)
                if len(soil_px) == 0:
                    continue
                _blur = roi_blur(img_arr, soil_pts)   # once per soil ROI (does not vary by ref)
                for ref_label, ref_type, ref_key, ref_roi in _ref_targets(rois):
                    # Filename "ref" tags are authoritative for which cards are in frame:
                    # skip a reference the filename says isn't there (mislabeled ROI).
                    if fn_meta['cards'] and ref_label not in fn_meta['cards'] and \
                            REF_LABEL_TO_FILECARD.get(ref_label) not in fn_meta['cards']:
                        continue
                    # Same-light matching: a tagged-light soil is only corrected by a
                    # reference in the SAME light (a ref lit differently would correct for
                    # the wrong illuminant -> invalid). Blank-light soil keeps the old
                    # "any ref" behaviour; a blank-light ref is unverified, so it is only
                    # usable for blank-light soils (never guessed onto a tagged soil).
                    _ref_light = ref_roi.get('light') if isinstance(ref_roi, dict) else None
                    if roi_light and _ref_light != roi_light:
                        continue
                    is_spyder = (ref_type == 'SpyderChecker24')
                    # Reference-aware candidate reduction: the Spyder self-calibrates, so it
                    # wants a plain mean; the neutral cards want drop-darkest + mean (anti-shadow).
                    red = {'production': reduce_production,
                           'candidate': reduce_candidate_mean if is_spyder else reduce_candidate}
                    ideal = types.get(ref_type, {}).get('ideal')
                    if not is_spyder and ideal is None:
                        continue
                    out = {'id': m['id'], 'filename': filename, 'source': source,
                           'soil_roi': soil_key, 'sample': sample, 'ref': ref_label, 'state': state_label,
                           'lighting': fn_meta.get('weather') or fn_meta.get('lighting') or m.get('weather'),
                           'light_type': roi_light or '',
                           'angle': m.get('angle', ''),
                           'device': m.get('device'),
                           'truth_munsell': truth, 'truth_munsell_book': truth_bk, 'truth_munsell_spectro': truth_sp}
                    _se = roi_exposure(soil_px)
                    out['soil_clip'] = round(_se['clip'], 4) if _se['clip'] is not None else ''
                    out['soil_lum'] = round(_se['lum'], 1) if _se['lum'] is not None else ''
                    out['soil_blur'] = round(_blur, 1) if _blur is not None else ''
                    out['frame_clip'] = round(_fclip, 4)
                    out['ref_clip'] = ''
                    out['ref_lum'] = ''
                    out['overexposed'] = ''
                    out['capture_damaged'] = ''
                    corr = {}
                    if is_spyder:
                        meas = sample_spyder(img_arr, sc(ref_roi['pts']))
                        if meas is None:
                            continue
                        _re = roi_exposure(np.array(meas, float))
                        out['ref_clip'] = round(_re['clip'], 4) if _re['clip'] is not None else ''
                        out['ref_lum'] = round(_re['lum'], 1) if _re['lum'] is not None else ''
                        coef = fit_spyder_multivariate(meas)   # notebook Step 6 (cross-channel)
                        for mode in ('production', 'candidate'):
                            corrected_px = apply_spyder_multivariate(soil_px, coef)
                            corr[mode] = red[mode](corrected_px)
                        # alternate = candidate for the self-calibrating Spyder (bias added later)
                        impr_lab = rgb_to_lab(corr['candidate']) if corr['candidate'] is not None else None
                    else:
                        ref_px = extract_pixels_from(img_arr, sc(ref_roi['pts']))
                        if len(ref_px) == 0:
                            continue
                        _re = roi_exposure(ref_px)
                        out['ref_clip'] = round(_re['clip'], 4) if _re['clip'] is not None else ''
                        out['ref_lum'] = round(_re['lum'], 1) if _re['lum'] is not None else ''
                        for mode in ('production', 'candidate'):
                            soil_rgb = red[mode](soil_px)
                            ref_rgb = red[mode](ref_px)
                            corr[mode] = correct(soil_rgb, ref_rgb, ideal)
                        # alternate WB: WhiBal grey + white multi-patch gain when the white
                        # patch is annotated (measured: grey+white beats grey alone ~0.8 dE00).
                        soil_rgb_i = reduce_candidate(soil_px)
                        ref_rgb_i = reduce_candidate(ref_px)
                        _wroi = _same_light_ref(rois, 'WhiBal (White)', _ref_light)
                        if ref_type == 'WhiBal (Gray)' and _wroi is not None:
                            white_px = extract_pixels_from(img_arr, sc(_wroi['pts']))
                            ipairs = [(ref_rgb_i, ideal)]
                            if len(white_px):
                                ipairs.append((reduce_candidate(white_px), types.get('WhiBal (White)', {}).get('ideal')))
                            impr_rgb = correct_gain_pairs(soil_rgb_i, ipairs)
                        else:
                            impr_rgb = correct(soil_rgb_i, ref_rgb_i, ideal)
                        impr_lab = rgb_to_lab(impr_rgb) if impr_rgb else None
                    out['production_rgb'] = ','.join(str(int(v)) for v in corr['production']) if corr.get('production') is not None else ''
                    out['candidate_rgb'] = ','.join(str(int(v)) for v in corr['candidate']) if corr.get('candidate') is not None else ''
                    # capture damage = blown highlights on the soil or the whole frame
                    # (colour unrecoverable). ref_clip is NOT predictive -> dropped.
                    _sc = out['soil_clip'] if out['soil_clip'] != '' else 0.0
                    _fc = out['frame_clip'] if out['frame_clip'] != '' else 0.0
                    out['overexposed'] = 'TRUE' if capture_damaged(_sc, _fc) else ''
                    out['capture_damaged'] = out['overexposed']
                    rows.append(out)
                    pending.append({'prod_rgb': corr['production'], 'cand_rgb': corr['candidate'], 'impr_lab': impr_lab,
                                    'prod_lab': rgb_to_lab(corr['production']) if corr['production'] is not None else None,
                                    'cand_lab': rgb_to_lab(corr['candidate']) if corr['candidate'] is not None else None,
                                    'truth': truth, 'truth_book': truth_bk, 'truth_spectro': truth_sp,
                                    'lab_tune': lab_tune, 'lab_book': lab_book, 'lab_spectro': lab_sp})

                    # Calibrated-ideal variant: if this reference has a measured/
                    # calibrated ideal (e.g. grey card ~150 vs the app's 118), score it
                    # too so we see BOTH the app-aligned and the calibrated dE00.
                    cal_ideal = types.get(ref_type, {}).get('calibrated_ideal')
                    if cal_ideal is not None and not is_spyder:
                        out2 = dict(out)
                        out2['ref'] = ref_label + ' (cal)'
                        corr2 = {}
                        for mode in ('production', 'candidate'):
                            corr2[mode] = correct(red[mode](soil_px), red[mode](ref_px), cal_ideal)
                        out2['production_rgb'] = ','.join(str(int(v)) for v in corr2['production']) if corr2.get('production') is not None else ''
                        out2['candidate_rgb'] = ','.join(str(int(v)) for v in corr2['candidate']) if corr2.get('candidate') is not None else ''
                        rows.append(out2)
                        pending.append({'prod_rgb': corr2['production'], 'cand_rgb': corr2['candidate'], 'impr_lab': None,
                                    'prod_lab': rgb_to_lab(corr2['production']) if corr2['production'] is not None else None,
                                    'cand_lab': rgb_to_lab(corr2['candidate']) if corr2['candidate'] is not None else None,
                                    'truth': truth, 'truth_book': truth_bk, 'truth_spectro': truth_sp,
                                    'lab_tune': lab_tune, 'lab_book': lab_book, 'lab_spectro': lab_sp})

    if not rows:
        print('No soil+reference pairs found.')
        return

    # --- alternate pipeline: learned bias correction (5-fold CV, honest: each measurement
    # is corrected by a model fit on the OTHER folds). measuredLab -> trueLab, applied to
    # the alternate WB result, then back to RGB for the same app-faithful scoring.
    idx_lab = []
    for i, p in enumerate(pending):
        if p.get('impr_lab') is None:
            continue
        try:
            tl = np.asarray(p['lab_tune'], float)
        except Exception:
            continue
        idx_lab.append((i, p['impr_lab'], tl))
    if idx_lab:
        # Photo-grouped 5-fold CV (honest): every measurement from one capture lands in the
        # same fold, so a photo's dry/wet/refs never leak between train and test.
        rng = np.random.default_rng(0)
        uniq = sorted(set(rows[i]['filename'] for i, _, _ in idx_lab))
        rng.shuffle(uniq)
        fn_fold = {fn: k % 5 for k, fn in enumerate(uniq)}
        fold_idx = [[] for _ in range(5)]
        for e, (i, ml, tl) in enumerate(idx_lab):
            fold_idx[fn_fold[rows[i]['filename']]].append(e)

        def _dmg(e):
            return rows[idx_lab[e][0]].get('capture_damaged') == 'TRUE'

        def _pairs(es):
            return [(idx_lab[e][1], idx_lab[e][2],
                     rows[idx_lab[e][0]]['state'], rows[idx_lab[e][0]]['source'], rows[idx_lab[e][0]]['ref']) for e in es]

        def _cv(train_pred, test_pred):
            """Held-out Lab dE00 (photo-grouped 5-fold). Returns (mean, n)."""
            errs = []
            for k in range(5):
                te = [e for e in fold_idx[k] if test_pred(e)]
                tr = [e for e in range(len(idx_lab))
                      if fn_fold[rows[idx_lab[e][0]]['filename']] != k and train_pred(e)]
                if not tr or not te:
                    continue
                W = fit_bias(_pairs(tr))
                for e in te:
                    i, ml, tl = idx_lab[e]
                    r = rows[i]
                    errs.append(deltaE00(apply_bias(W, ml, r['state'], r['source'], r['ref']), tl))
            return (float(np.mean(errs)) if errs else float('nan')), len(errs)

        clean = lambda e: not _dmg(e)  # noqa: E731
        ug_mean, ug_n = _cv(lambda e: True, clean)   # fit on ALL train, score clean test
        ga_mean, ga_n = _cv(clean, clean)            # fit on non-damaged train, score clean test
        print(f'  quality-gate validation (held-out Lab dE00 on CLEAN measurements):')
        print(f'    fit on ALL train      : {ug_mean:.3f}  (n={ug_n})')
        print(f'    fit on non-damaged    : {ga_mean:.3f}  (n={ga_n})')

        # production correction: fit on NON-damaged train (gate), apply to every test
        # measurement (damaged ones are still corrected + scored, they just don't drag the fit).
        for k in range(5):
            te = fold_idx[k]
            tr = [e for e in range(len(idx_lab)) if fn_fold[rows[idx_lab[e][0]]['filename']] != k and clean(e)]
            W = fit_bias(_pairs(tr))
            for e in te:
                i, ml, _ = idx_lab[e]
                r = rows[i]
                pending[i]['impr_lab'] = np.asarray(apply_bias(W, ml, r['state'], r['source'], r['ref']), float)
        # Save the fitted bias model (fit on NON-damaged measurements) + a sample of
        # measured->true pairs, for visualization and traceability.
        _allp = _pairs([e for e in range(len(idx_lab)) if clean(e)])
        _W = fit_bias(_allp)
        _sample = [[list(map(float, ml)), list(map(float, tl)), s, sr, rf] for ml, tl, s, sr, rf in _allp[::max(1, len(_allp)//500)]]
        json.dump({'W': np.asarray(_W).tolist(), 'REF_COND': REF_COND, 'pairs': _sample},
                  open(os.path.join(OUT, 'bias_model.json'), 'w'))
        # full measured->true pairs + quality flags (for offline audit / gate tuning)
        _bp = [[list(map(float, idx_lab[e][1])), list(map(float, idx_lab[e][2])),
                rows[idx_lab[e][0]]['state'], rows[idx_lab[e][0]]['source'], rows[idx_lab[e][0]]['ref'],
                rows[idx_lab[e][0]]['filename'], bool(_dmg(e))] for e in range(len(idx_lab))]
        json.dump(_bp, open(os.path.join(OUT, 'bias_pairs.json'), 'w'))
    for p in pending:
        p.setdefault('impr_lab', None)

    # ---- Unified scoring: ONE colour-science pipeline (CIE / D65, one Munsell<->Lab,
    # one dE00). This replaces the old munsell.js / delta-e snap_batch path so every
    # number (raw, rounded, snap) is traceable and consistent with the bias correction.
    specs = load_soil_colors()
    def _prep(lab, rgb):
        """Everything computed ONCE in Lab. lab = corrected Lab (the scoring domain);
        rgb = optional display sRGB (production/candidate only) — never round-tripped."""
        if lab is None:
            return None
        chip, snap_de, chip_lab = nearest_valid(lab, specs)
        src = rgb if rgb is not None else lab_to_rgb_float(lab)
        rgbstr = ','.join(str(int(round(max(0.0, min(255.0, v))))) for v in src)
        return lab_to_munsell(lab), chip, chip_lab, snap_de, rgbstr
    def _de(lab, chip_lab, truth_lab):
        """(raw dE00 vs truth, rounded-to-chip dE00 vs truth). Pure Lab — no Munsell hop."""
        if lab is None or truth_lab is None:
            return '', ''
        raw = round(deltaE00(lab, truth_lab), 3)
        return raw, (round(deltaE00(chip_lab, truth_lab), 3) if chip_lab is not None else '')
    for out, p in zip(rows, pending):
        for key, lab, rgb in (('production', p.get('prod_lab'), p.get('prod_rgb')),
                             ('candidate', p.get('cand_lab'), p.get('cand_rgb')),
                             ('alternate', p.get('impr_lab'), None)):
            pre = _prep(lab, rgb)
            if pre is None:
                for _f in ('munsell', 'valid', 'accepted', 'rgb', 'dE00', 'rounded_dE00',
                           'dE00_book', 'rounded_dE00_book', 'dE00_spectro', 'rounded_dE00_spectro'):
                    out[f'{key}_{_f}'] = ''
                continue
            munsell, chip, chip_lab, snap_de, rgbstr = pre
            out[f'{key}_munsell'] = munsell
            out[f'{key}_valid'] = chip
            out[f'{key}_accepted'] = snap_de < THRESHOLD
            out[f'{key}_rgb'] = rgbstr
            r, rd = _de(lab, chip_lab, p.get('lab_tune'))      # primary: spectro -> book
            out[f'{key}_dE00'] = r
            out[f'{key}_rounded_dE00'] = rd
            rb, rdb = _de(lab, chip_lab, p.get('lab_book'))    # vs human Munsell-book truth
            out[f'{key}_dE00_book'] = rb
            out[f'{key}_rounded_dE00_book'] = rdb
            rs, rds = _de(lab, chip_lab, p.get('lab_spectro'))  # vs spectrometer truth
            out[f'{key}_dE00_spectro'] = rs
            out[f'{key}_rounded_dE00_spectro'] = rds

    cols = ['id','filename','source','soil_roi','sample','ref','state','lighting','light_type','angle','device',
            'truth_munsell','truth_munsell_book','truth_munsell_spectro',
            'soil_clip','soil_lum','soil_blur','frame_clip','ref_clip','ref_lum','overexposed','capture_damaged',
            'production_munsell','production_dE00','production_valid','production_rounded_dE00','production_accepted','production_rgb',
            'production_dE00_book','production_rounded_dE00_book','production_dE00_spectro','production_rounded_dE00_spectro',
            'candidate_munsell','candidate_dE00','candidate_valid','candidate_rounded_dE00','candidate_accepted','candidate_rgb',
            'candidate_dE00_book','candidate_rounded_dE00_book','candidate_dE00_spectro','candidate_rounded_dE00_spectro',
            'alternate_munsell','alternate_dE00','alternate_valid','alternate_rounded_dE00','alternate_accepted','alternate_rgb',
            'alternate_dE00_book','alternate_rounded_dE00_book','alternate_dE00_spectro','alternate_rounded_dE00_spectro']
    with open(RESULTS, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    def lst(k): return [r[k] for r in rows if r[k] not in (None, '')]
    def m(k):
        v = lst(k); return np.mean(v) if v else float('nan')
    print(f'\nScored {len(rows)} (soil x reference) pairs — raw corrected vs truth, and rounded-to-book vs truth:')
    for ref in REF_CARDS:
        sub = [r for r in rows if r['ref'] == ref]
        if not sub: continue
        def sm(k):
            v = [r[k] for r in sub if r[k] != '']; return np.mean(v) if v else float('nan')
        print(f'  {ref:11s} n={len(sub):3d}  RAW prod={sm("production_dE00"):6.2f} cand={sm("candidate_dE00"):6.2f} impr={sm("alternate_dE00"):6.2f}')
    print(f'\n  overall RAW      prod={m("production_dE00"):.2f}  cand={m("candidate_dE00"):.2f}  impr={m("alternate_dE00"):.2f}')
    print(f'  overall ROUNDED  prod={m("production_rounded_dE00"):.2f}  cand={m("candidate_rounded_dE00"):.2f}  impr={m("alternate_rounded_dE00"):.2f}')
    wins = sum(1 for r in rows if r['candidate_rounded_dE00'] != '' and r['alternate_rounded_dE00'] != '' and r['alternate_rounded_dE00'] < r['candidate_rounded_dE00'])
    print(f'  alternate beats candidate on {wins}/{len(rows)} ROUNDED')
    print(f'\nwrote {RESULTS} ({len(rows)} rows)')


if __name__ == '__main__':
    main()