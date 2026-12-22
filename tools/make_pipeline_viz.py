#!/usr/bin/env python3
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
"""Generate outputs/pipeline.html — the data-driven pipeline flowchart (Project #4).

Reads the stage registry in pipeline/stages.py (letter, name, summary per stage, plus a
verification hook per stage), runs those checks against run_eval.py, and renders:

  * a header with a file picker (the photo registry) and a pipeline picker,
  * a dagre-laid-out flowchart in which the road NOT taken is greyed, not deleted,
  * a card per stage: letter | name | summary | a RESERVED box for its visual (part 4),
  * the side-by-side comparison table at the bottom of the page.

If any stage check fails, the page says so at the top instead of quietly drawing a
diagram that no longer matches the code.

Read-only w.r.t. data. Usage:  python tools/make_pipeline_viz.py
"""
import csv
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from paths import DATA, OUT, ROOT  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'pipeline'))
from stages import (STAGES, EDGES, ALL_PIPELINES, pipelines_for,  # noqa
                    verify_all, verify_edges, DIVERGENCES)

ASSETS = os.path.join(os.path.dirname(HERE), 'assets', 'dagre.min.js')
MANIFEST = os.path.join(DATA, 'manifest.csv')


def _thumb_data_uri(path, max_side=600):
    """A proportional thumbnail of `path` as a data URI, fitted inside max_side^2.

    600px = 2x the stage-A thumbnail, so ONE embedded copy serves both the 300px card
    and the 600px capture panel above the flow. Embedded rather than linked: a linked
    thumbnail has to survive whatever origin the page is opened from (the in-app preview
    uses an isolated origin that refuses sibling files), and DNG/HEIC sources are not
    renderable by a browser anyway. The display copy is used because it is the same
    decode the ROIs are drawn in, so the overlay lines up 1:1.
    """
    import base64
    import io
    try:
        from PIL import Image
        im = Image.open(path).convert('RGB')
    except Exception:
        return None, (0, 0)
    nat = im.size
    im.thumbnail((max_side, max_side), Image.LANCZOS)   # proportional, no distortion
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=72, optimize=True)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'), nat


# The reference dropdown: exactly these, and only when the photo has what they need.
# The two WhiBal entries are not cosmetic -- they are the two white-balance paths at
# stage L: "(Grey)" is the single-anchor gain to 182, "(Grey and White)" is the
# multi-patch least-squares over both anchors (182 + 240) that candidate plus uses.
REF_OPTIONS = [
    ('WhiBal (Grey)', ['WhiBal (Gray)']),
    ('WhiBal (Grey and White)', ['WhiBal (Gray)', 'WhiBal (White)']),
    ('18% Grey Card', ['18% Gray']),
    ('Printer Paper', ['Printer paper']),
    ('Post-it', ['Yellow Postit']),
]
SOIL_STATES = ['Dry', 'Wet']


def load_ideals():
    """reference type -> its ideal RGB, from roi_types.json -- the same file
    run_eval.py reads. The stage-I visual's white balance uses these."""
    try:
        return {t['name']: t['ideal'] for t in json.load(open(os.path.join(DATA, 'roi_types.json')))
                if t.get('ideal')}
    except Exception:
        return {}


def load_roi_colours():
    p = os.path.join(DATA, 'roi_types.json')
    try:
        return {t['name']: t.get('color') or '#888' for t in json.load(open(p))}
    except Exception:
        return {}


def load_annotations():
    """filename -> the ROIs the user drew, for the ones a reference option can select."""
    p = os.path.join(DATA, 'annotations.json')
    if not os.path.exists(p):
        return {}
    colours = load_roi_colours()
    wanted = {t for _, types in REF_OPTIONS for t in types}
    out = {}
    for fn, e in json.load(open(p)).items():
        refs, soils = [], []
        for key, v in (e.get('rois') or {}).items():
            if not isinstance(v, dict):
                continue
            pts = v.get('pts') or []
            if not pts:
                continue
            if v.get('role') == 'soil':
                soils.append({'name': key, 'sample': v.get('sample') or '',
                              'state': v.get('state') or '', 'light': v.get('light') or '',
                              'color': colours.get('Soil', '#c8a87c'), 'pts': pts})
            else:
                typ = v.get('type') or key
                if typ not in wanted:
                    continue              # SpyderChecker, Munsell sheet/chips: not selectable
                refs.append({'type': typ, 'color': colours.get(typ, '#888'), 'pts': pts})
        if refs or soils:
            out[fn] = {'refs': refs, 'soils': soils}
    return out


def load_registry():
    """The photo registry: what the file dropdown lists."""
    rois = load_annotations()
    out = []
    with open(MANIFEST, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fn = r.get('filename') or ''
            if not fn:
                continue
            low = fn.lower()
            source = 'raw' if low.endswith(('.dng',)) else 'post'
            disp = r.get('display_path') or ''
            full = os.path.join(ROOT, disp) if not os.path.isabs(disp) else disp
            thumb, nat = _thumb_data_uri(full) if os.path.exists(full) else (None, (0, 0))
            a = rois.get(fn) or {'refs': [], 'soils': []}
            have = {x['type'] for x in a['refs']}
            # a reference option exists only if the photo carries every ROI it needs
            have_refs = [lab for lab, types in REF_OPTIONS if all(t in have for t in types)]
            have_states = [s for s in SOIL_STATES
                           if any(x['state'] == s for x in a['soils'])]
            out.append({
                'filename': fn,
                'source': source,
                'id': r.get('id') or '',
                'state': r.get('state') or '',
                'device': r.get('device') or '',
                'thumb': thumb,
                'w': nat[0], 'h': nat[1],
                'refs': a['refs'], 'soils': a['soils'],
                'local': r.get('local_path') or '',
                'refOptions': have_refs,
                'stateOptions': have_states,
            })
    out.sort(key=lambda d: d['filename'])
    return out


# ---- stage E visual: exact pixel values from the working array ---------------
# Any pixel value shown on the page must be the numbers the harness measures: the
# working array loaded from local_path (rawpy decode for DNG rows) -- NEVER from the
# thumbnails (display copies are re-encoded). Cached in outputs/e_samples.json and
# written incrementally, because the first build decodes every DNG once.
E_PATCH = 12
E_CACHE = os.path.join(OUT, 'e_samples.json')


def _working_array(local_path, source):
    import run_eval                      # the harness's own loaders, exactly
    return (run_eval.decode_raw_srgb(local_path) if source == 'raw'
            else run_eval.load_srgb_array(local_path))


def collect_esamples(registry):
    cache = json.load(open(E_CACHE)) if os.path.exists(E_CACHE) else {}
    todo = [r for r in registry if r['filename'] not in cache and r.get('local')]
    for i, r in enumerate(todo):
        arr = _working_array(os.path.join(ROOT, r['local']), r['source'])
        if arr is None:
            continue
        H, W = arr.shape[:2]
        rng = random.Random(r['filename'])    # "Random sample": one seeded spot per photo
        x0 = rng.randrange(0, W - E_PATCH)
        y0 = rng.randrange(0, H - E_PATCH)
        cache[r['filename']] = {
            'x0': int(x0), 'y0': int(y0), 'H': int(H), 'W': int(W),
            'cells': [[[int(v) for v in arr[y0 + rr][x0 + cc]] for cc in range(E_PATCH)]
                      for rr in range(E_PATCH)],
        }
        tmp = E_CACHE + '.tmp'
        json.dump(cache, open(tmp, 'w'))       # atomic-ish, survives interruptions
        os.replace(tmp, E_CACHE)
        print(f'  sampled working array {i + 1}/{len(todo)}  {r["filename"][:60]}')
    return {r['filename']: cache[r['filename']] for r in registry if r['filename'] in cache}


# ---- J/K/L/M visuals: the reduction, from the working array -------------------
# Per photo per ROI: the median-cut(5) decomposition (all boxes, counts and
# centroids, using the harness's own mediancut helpers) plus the RESULT colours
# of both reducers (run_eval.reduce_production / reduce_candidate on the real
# working-array pixels). Cached in outputs/roi_stats.json, incremental.
ROISTATS = os.path.join(OUT, 'roi_stats.json')


def _mc_boxes(px):
    from mediancut import VBox, _tighten, _split, _centroid, KSHIFT
    q = (np.clip(px, 0, 255).astype(np.int64)) >> KSHIFT
    histo = {}
    for r, g, b in q:
        k = (int(r), int(g), int(b))
        histo[k] = histo.get(k, 0) + 1
    if not histo:
        return []
    rs = [k[0] for k in histo]; gs = [k[1] for k in histo]; bs = [k[2] for k in histo]
    seed = VBox(min(rs), max(rs), min(gs), max(gs), min(bs), max(bs))
    _tighten(histo, seed)
    boxes = [seed]
    loops = 0
    while len(boxes) < 5 and loops < 1000:
        loops += 1
        top_i = max(range(len(boxes)), key=lambda i: (boxes[i].count, boxes[i].volume))
        top = boxes[top_i]
        if top.r1 == top.r2 and top.g1 == top.g2 and top.b1 == top.b2:
            break
        boxes.pop(top_i)
        left, right = _split(histo, top)
        if left.count > 0:
            boxes.append(left)
        if right.count > 0:
            boxes.append(right)
    out = []
    for b in boxes:
        cent = _centroid(histo, b)
        mask = ((q[:, 0] >= b.r1) & (q[:, 0] <= b.r2) & (q[:, 1] >= b.g1) & (q[:, 1] <= b.g2)
                & (q[:, 2] >= b.b1) & (q[:, 2] <= b.b2))
        idx = np.flatnonzero(mask)
        samp = idx[::max(1, len(idx) // 8)][:8] if len(idx) else []
        out.append({'count': int(b.count),
                    'centroid': [round(float(x), 1) for x in cent],
                    'sample': [[int(x) for x in px[i]] for i in samp]})
    return out


def collect_roistats(registry):
    cache = json.load(open(ROISTATS)) if os.path.exists(ROISTATS) else {}
    todo = [r for r in registry if r['filename'] not in cache and r.get('local')]
    if todo:
        import run_eval                      # the harness's own loaders + reducers
        for i, r in enumerate(todo):
            lp = os.path.join(ROOT, r['local'])
            arr = (run_eval.decode_raw_srgb(lp) if r['source'] == 'raw'
                   else run_eval.load_srgb_array(lp))
            if arr is None:
                continue
            stats = {}
            rois = ([(so.get('name') or 'soil', so['pts']) for so in r.get('soils', [])]
                    + [(rf.get('type') or 'ref', rf['pts']) for rf in r.get('refs', [])])
            for key, pts in rois:
                px = run_eval.extract_pixels_from(arr, pts)
                if len(px) == 0:
                    continue
                prod = run_eval.reduce_production(px)
                cand = run_eval.reduce_candidate(px)
                stats[key] = {
                    'boxes': _mc_boxes(px),
                    'prodResult': [int(round(x)) for x in prod] if prod else None,
                    'candResult': [int(round(x)) for x in cand] if cand else None,
                }
            cache[r['filename']] = stats
            tmp = ROISTATS + '.tmp'
            json.dump(cache, open(tmp, 'w'))
            os.replace(tmp, ROISTATS)
            print(f'  reduced ROIs {i + 1}/{len(todo)}  {r["filename"][:60]}')
    return {r['filename']: cache.get(r['filename'], {}) for r in registry}


# ---- full-resolution stage crops ----------------------------------------------
# The visuals must show what the ALGORITHM sees: the working array at full photo
# resolution, never the embedded 600px display thumbnail. Each photo gets a
# context region (union of all ROIs + margin, for the marks stage) and one crop
# per ROI (the ROI's own bounding box). Crops are plain JPEGs of the working
# array; the ROI polygon is applied at DISPLAY time as a CSS clip-path, so only
# the pixels that move on to the next stage are ever shown. Where the >250 drop
# rule removes pixels (rare), a transparent PNG variant is written for that ROI.
CROPDIR = os.path.join(OUT, 'crops')
CROPMAN = os.path.join(OUT, 'crop_manifest.json')
CARD = (255, 253, 247)          # only used as PNG backdrop where pixels are dropped


def _roi_key(r, so):
    return so.get('name') or 'soil'


def collect_crops(registry):
    os.makedirs(CROPDIR, exist_ok=True)
    cache = json.load(open(CROPMAN)) if os.path.exists(CROPMAN) else {}
    todo = [r for r in registry if r['filename'] not in cache and r.get('local')]
    if todo:
        import run_eval
        from PIL import Image, ImageDraw
        for i, r in enumerate(todo):
            lp = os.path.join(ROOT, r['local'])
            arr = (run_eval.decode_raw_srgb(lp) if r['source'] == 'raw'
                   else run_eval.load_srgb_array(lp))
            if arr is None:
                continue
            H_, W_ = arr.shape[:2]
            idx = registry.index(r)
            entry = {'region': None, 'rois': {}}
            rois = [(so.get('name') or 'soil', so['pts']) for so in r.get('soils', [])] + \
                   [(rf.get('type') or 'ref', rf['pts']) for rf in r.get('refs', [])]
            boxes = []
            for key, pts in rois:
                xs = [p['x'] for p in pts]
                ys = [p['y'] for p in pts]
                boxes.append((key, pts, max(0, int(min(xs))), max(0, int(min(ys))),
                              min(W_, int(max(xs)) + 1), min(H_, int(max(ys)) + 1)))
            # context region: every ROI + 20% margin
            if boxes:
                gx0 = max(0, int(min(b[2] for b in boxes) - 0.2 * (max(b[4] for b in boxes) - min(b[2] for b in boxes))))
                gy0 = max(0, int(min(b[3] for b in boxes) - 0.2 * (max(b[5] for b in boxes) - min(b[3] for b in boxes))))
                gx1 = min(W_, int(max(b[4] for b in boxes) + 0.2 * (max(b[4] for b in boxes) - min(b[2] for b in boxes))))
                gy1 = min(H_, int(max(b[5] for b in boxes) + 0.2 * (max(b[5] for b in boxes) - min(b[3] for b in boxes))))
                k = min(1.0, 1600.0 / max(1, gx1 - gx0, gy1 - gy0))
                im = Image.fromarray(arr[gy0:gy1, gx0:gx1])
                if k < 1.0:
                    im = im.resize((max(1, int((gx1 - gx0) * k)), max(1, int((gy1 - gy0) * k))), Image.LANCZOS)
                fn = f'p{idx:04d}.region.jpg'
                im.convert('RGB').save(os.path.join(CROPDIR, fn), quality=78, optimize=True)
                entry['region'] = [gx0, gy0, gx1 - gx0, gy1 - gy0, fn, round(k, 4)]
            for key, pts, x0, y0, x1, y1 in boxes:
                if x1 <= x0 or y1 <= y0:
                    continue            # degenerate ROI (entirely outside the image)
                crop = arr[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                fn = f'p{idx:04d}.{key}.jpg'
                Image.fromarray(crop).convert('RGB').save(os.path.join(CROPDIR, fn), quality=85, optimize=True)
                # the honest >250 drop: where pixels are actually dropped, write a
                # transparent PNG variant so the card shows through (not a card
                # colour guess) -- elsewhere the JPEG is reused as-is
                hfile = None
                if crop.size:
                    over = np.all(crop > 250, axis=2)
                    if over.any():
                        rgba = np.dstack([crop, np.where(over, 0, 255).astype(np.uint8)])
                        hfile = f'p{idx:04d}.{key}.h.png'
                        Image.fromarray(rgba, 'RGBA').save(os.path.join(CROPDIR, hfile))
                entry['rois'][key] = [x0, y0, x1 - x0, y1 - y0, fn, hfile]
            cache[r['filename']] = entry
            tmp = CROPMAN + '.tmp'
            json.dump(cache, open(tmp, 'w'))
            os.replace(tmp, CROPMAN)
            if (i + 1) % 40 == 0 or i + 1 == len(todo):
                print(f'  cropped {i + 1}/{len(todo)}  {r["filename"][:56]}')
    return {r['filename']: cache.get(r['filename']) for r in registry}


# ---- stage B visual: the RAW decode trio (mosaic -> linear -> sRGB) ----------
# The handover's "option 2": three views of the same photo at the three stages of
# the raw route, plus one tracked pixel through the sequence. Flaw fixes from the
# handover: (a) the tracked pixel is a mid-bright one (a darker pixel clips to 0
# at black level and stays 0 -- noted in a footnote); (b) the middle image is
# brightened for display ONLY and labelled as such. Every value comes from the
# harness's own decode (run_eval.decode_raw_srgb's rawpy call).
BTRIO = os.path.join(OUT, 'b_trio.json')


def _apply(a, tag):
    """apply one of the 8 orientations: tag = (rot90 k, mirror-first?)"""
    k, m = tag
    t = a[:, ::-1] if m else a
    return np.rot90(t, k)


def _match_orientation(sensor_order, display_order):
    """the orientation rawpy's auto-flip applies, found by VALUE matching (shape
    matching is ambiguous: 90 CW and 90 CCW both swap the dims)."""
    best, best_score = None, 1e18
    for k in range(4):
        for m in (False, True):
            t = _apply(sensor_order, (k, m))
            if t.shape != display_order.shape:
                continue
            score = float(np.mean(np.abs(t[::64, ::64] - display_order[::64, ::64])))
            if score < best_score:
                best, best_score = (k, m), score
    return best or (0, False)


def collect_btrio(registry):
    os.makedirs(CROPDIR, exist_ok=True)
    cache = json.load(open(BTRIO)) if os.path.exists(BTRIO) else {}
    todo = [r for r in registry if r['filename'] not in cache
            and r.get('local') and r['source'] == 'raw']
    if todo:
        import rawpy
        import run_eval
        from PIL import Image
        for i, r in enumerate(todo):
            lp = os.path.join(ROOT, r['local'])
            idx = registry.index(r)
            try:
                with rawpy.imread(lp) as raw:
                    sensor = raw.raw_image_visible.astype(np.float64)
                    black = float(np.min(raw.black_level_per_channel)) \
                        if raw.black_level_per_channel else 0.0
                    white = float(raw.white_level) or 65535.0
                    lin = raw.postprocess(
                        demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                        use_camera_wb=True, output_bps=16,
                        no_auto_bright=False, gamma=(1, 1),
                        output_color=rawpy.ColorSpace.sRGB).astype(np.float64) / 65535.0
                srgb = np.clip(run_eval.linear_to_srgb(lin), 0, 255)
                # sensor-order decode of the SAME demosaic -> learn the orientation
                # rawpy's auto flip uses, so the mosaic and the tracked site align
                with rawpy.imread(lp) as raw2:
                    lin_sen = raw2.postprocess(
                        demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                        use_camera_wb=True, output_bps=16,
                        no_auto_bright=False, gamma=(1, 1),
                        output_color=rawpy.ColorSpace.sRGB,
                        user_flip=0).astype(np.float64) / 65535.0
                tag = _match_orientation(lin_sen, lin)
                mos_sen = np.clip((sensor - black) / max(1.0, white - black), 0, 1)
                mos = _apply(mos_sen, tag) * 255.0
                # a mid-bright tracked pixel: 80th-percentile luminance of soil_1
                lum = (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2])
                soils = [so['pts'] for so in r.get('soils', [])]
                if soils:
                    pts = soils[0]
                    xs = [p['x'] for p in pts]; ys = [p['y'] for p in pts]
                    x0, x1 = int(min(xs)), int(max(xs)) + 1
                    y0, y1 = int(min(ys)), int(max(ys)) + 1
                    x0, y0 = max(0, x0), max(0, y0)
                    win = lum[y0:min(y1, lum.shape[0]), x0:min(x1, lum.shape[1])]
                else:
                    win = lum[::8, ::8]
                    x0 = y0 = 0
                if win.size == 0:
                    win = lum[::8, ::8]; x0 = y0 = 0
                target = float(np.percentile(win, 80))
                dist = np.abs(win - target)
                wy, wx = np.unravel_index(int(np.argmin(dist)), dist.shape)
                ty, tx = int(y0 + wy), int(x0 + wx)
                # the sensor-order mosaic value at the tracked site: track the
                # sensor indices through the same orientation transform
                yi, xi = np.indices(mos_sen.shape)
                sy = int(_apply(yi, tag)[ty, tx]); sx = int(_apply(xi, tag)[ty, tx])
                mval = (float(sensor[sy, sx]) - black) / max(1.0, white - black)
                entry = {
                    'px': {
                        'y': ty, 'x': tx,
                        'mosaic': round(mval, 4),   # already normalized to 0-1
                        'linear': [round(float(lin[ty, tx, c]), 4) for c in range(3)],
                        'srgb': [int(float(srgb[ty, tx, c])) for c in range(3)],   # harness truncates
                        'darkClip': bool(lin[ty, tx].max() < 0.02),
                    },
                }
                imgs = [('m', mos), ('l', np.clip(lin * 3.0, 0, 1) ** 1.0), ('s', srgb / 255.0)]
                for tag, a in imgs:
                    fn = f'b{idx:04d}_{tag}.jpg'
                    im = Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8))
                    im.thumbnail((320, 320), Image.LANCZOS)
                    im.convert('RGB').save(os.path.join(CROPDIR, fn), quality=80, optimize=True)
                    entry[tag] = fn
                cache[r['filename']] = entry
            except Exception as exc:
                cache[r['filename']] = {'error': f'{type(exc).__name__}: {exc}'}
            tmp = BTRIO + '.tmp'
            json.dump(cache, open(tmp, 'w'))
            os.replace(tmp, BTRIO)
            if (i + 1) % 30 == 0 or i + 1 == len(todo):
                print(f'  raw trio {i + 1}/{len(todo)}  {r["filename"][:56]}')
    return {r['filename']: cache.get(r['filename']) for r in registry}


def side_by_side_table():
    """The comparison table from docs/pipeline-flowcharts.md, kept at the foot of the
    page. Numbers are the eval run of 2026-12-18 (see that document)."""
    rows = [
        ('Decode', 'rawpy (DNG) or ISP JPEG/HEIC', 'same', 'same'),
        ('Pixel extraction', 'mask, drop blown highlights', 'same', 'same'),
        ('Same-light reference rule', '—', '—', '<b>yes</b>'),
        ('Soil reduction', 'median-cut(5) &rarr; largest box (mode)',
         'drop darkest box &rarr; weighted mean',
         'drop darkest &rarr; weighted mean <i>(plain mean on the SpyderChecker)</i>'),
        ('Card reduction', 'median-cut(5) &rarr; largest box',
         'drop darkest &rarr; weighted mean',
         'drop darkest &rarr; weighted mean <i>(plain mean on the SpyderChecker)</i>'),
        ('White balance', 'gain &rarr; 1 card ideal', 'gain &rarr; 1 card ideal',
         '<b>multi-patch least-squares</b> (WhiBal grey+white) else 1 ideal'),
        ('Bias correction', 'none', 'none', '<b>learned Lab&rarr;Lab, held-out</b>'),
        ('Colour space', 'Lab (D65)', 'Lab (D65)', '<b>Lab (D65), end to end</b>'),
        ('Snap to book chip', '&Delta;E00 &lt; 5', '&Delta;E00 &lt; 5', '&Delta;E00 &lt; 5'),
        ('Mean rounded &Delta;E00', '10.16', '9.33', '<b>5.71</b>'),
    ]
    body = '\n'.join(
        '<tr><th>%s</th><td>%s</td><td>%s</td><td>%s</td></tr>' % r for r in rows)
    return ('<table class="sbs"><thead><tr><th>Stage</th><th>Production</th>'
            '<th>Candidate</th><th>Candidate plus</th></tr></thead><tbody>'
            + body + '</tbody></table>')


def build():
    registry = load_registry()
    if not any(r.get('local') and os.path.exists(os.path.join(ROOT, r['local']))
               for r in registry):
        raise SystemExit(
            'no photos found under photos/ -- pipeline.html is built from the '
            'synced photo library, so run `make sync` first.')
    registry = load_registry()
    esamples = collect_esamples(registry)
    roistats = collect_roistats(registry)
    croplist = collect_crops(registry)
    btrio = collect_btrio(registry)
    for r in registry:
        r['btrio'] = btrio.get(r['filename']) or None
    for r in registry:
        r['roistats'] = roistats.get(r['filename']) or {}
    for r in registry:
        r['esample'] = esamples.get(r['filename'])
        r.pop('local', None)          # paths stay out of the page
    checks = verify_all()
    ok_e, msg_e = verify_edges()
    failed = [(st.label, msg) for st, ok, msg in checks if not ok]
    if not ok_e:
        failed.append(('(flow edges)', msg_e))

    dagre_src = open(ASSETS, encoding='utf-8').read()

    # ---- stage cards, with the visual box reserved -----------------------------
    # Part 4 (the per-stage visual) is done one stage at a time. A-D are complete: a
    # proportional thumbnail of the chosen photo. Everything else keeps its reserved
    # box until we design it together.
    def _thumb(idp):
        return ('<img class="thumb" id="thumb%s" alt="the selected photo">'
                '<div class="vnote" id="thumb%sInfo"></div>') % (idp, idp)
    # A-D show the SAME thumbnail: one photo, one decode, four places. For a RAW
    # capture the display copy IS the raw decode (made with the same rawpy pass, so
    # the ROI overlay lines up 1:1); for POST it is the camera-processed image.
    VISUALS = {'A': _thumb('A'), 'B': '<div id="visualB"></div>', 'C': _thumb('C'), 'D': _thumb('D'),
               'E': '<div id="visualE"></div>',
               'F': '<div id="visualF"></div>',
               'G': '<div id="visualG"></div>',
               'H': '<div id="visualH"></div>',
               'I': '<div id="visualI"></div>',
               'J': '<div id="visualJ"></div>', 'K': '<div id="visualK"></div>',
               'L': '<div id="visualL"></div>', 'M': '<div id="visualM"></div>',
               'N': '<div id="visualN"></div>'}
    cards = []
    for st in STAGES:
        used = sorted(pipelines_for(st))
        # design rule: only pipelines that APPLY to a stage get a pill --
        # non-applicable ones are omitted entirely, never shown struck through
        chips = ''.join(f'<span class="chip on">{p}</span>' for p in used)
        note = f'<div class="snote">{st.note}</div>' if st.note else ''
        vis = VISUALS.get(st.id) or (
            '<div class="vlabel">visual — reserved</div>'
            f'<div class="vhint">{st.letter}. {st.name}: output not yet specified</div>')
        cards.append(f'''
    <div class="scard" id="card-{st.id}" data-branch="{st.branch or ''}">
      <div class="sletter">{st.letter}</div>
      <div class="sbody">
        <div class="sname">{st.name}</div>
        <div class="ssummary">{st.summary}</div>
        <div class="svar" id="var-{st.id}"></div>
        {note}
        <div class="schips">{chips}</div>
      </div>
      <div class="svisual" data-stage="{st.id}">{vis}</div>
    </div>''')

    banner = ('<div class="ok">All %d stages and the flow edges match '
              '<code>run_eval.py</code>.</div>' % (len(checks) + 1)) if not failed else (
        '<div class="bad"><b>This diagram is out of date.</b> %d stage(s) no longer '
        'match <code>run_eval.py</code>:<ul>%s</ul></div>' % (
            len(failed), ''.join(f'<li><b>{a}</b> — {b}</li>' for a, b in failed)))

    diverge = ('\n'.join(
        '<div class="diverge"><b>Diagram vs harness &mdash; %s</b><div>%s</div></div>' % (a, b)
        for a, b in DIVERGENCES) if DIVERGENCES else '')

    html = TEMPLATE.replace('__DAGRE__', dagre_src)
    html = html.replace('__BANNER__', banner)
    html = html.replace('__DIVERGE__', diverge)
    html = html.replace('__CARDS__', '\n'.join(cards))
    html = html.replace('__SBS__', side_by_side_table())
    html = html.replace('__STAGES__', json.dumps([
        {'id': st.id, 'letter': st.letter, 'name': st.name,
         'branch': st.branch, 'group': st.group,
         'pipelines': sorted(pipelines_for(st))} for st in STAGES]))
    html = html.replace('__EDGES__', json.dumps(EDGES))
    html = html.replace('__CROPS__', json.dumps(croplist))
    html = html.replace('__REGISTRY__', json.dumps(registry))
    html = html.replace('__REFOPTS__', json.dumps({lab: types for lab, types in REF_OPTIONS}))
    html = html.replace('__VARIANTS__', json.dumps({st.id: st.variants for st in STAGES}))
    html = html.replace('__IDEALS__', json.dumps(load_ideals()))
    return html, len(failed)


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Soil colour pipelines — stage by stage</title>
<style>
  body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:0;background:#f6f7f5;color:#1a1a1a}
  header{background:#173d2c;color:#fff;padding:18px 26px}
  header h1{margin:0 0 4px;font-size:20px}
  header .sub{opacity:.8;font-size:12px}
  .pick{display:flex;gap:22px;flex-wrap:wrap;align-items:flex-end;margin-top:14px}
  .pick label{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.05em;opacity:.75}
  .pick select{display:block;margin-top:4px;min-width:340px;padding:6px 8px;border-radius:6px;border:1px solid #2c5c46;background:#fff;font-size:13px}
  .wrap{padding:20px 26px 60px;max-width:1280px;margin:0 auto}
  .ok{background:#e7f4ec;border:1px solid #9dcbb0;color:#1c5136;padding:10px 14px;border-radius:8px;margin:0 0 18px}
  .bad{background:#fdecea;border:1px solid #e6a79d;color:#8a2116;padding:10px 14px;border-radius:8px;margin:0 0 18px}
  .bad ul{margin:6px 0 0 18px}
  /* the diagram and the harness deliberately disagree in places; say so */
  .diverge{background:#fff8e6;border:1px solid #e0c675;color:#6b5416;padding:10px 14px;
           border-radius:8px;margin:0 0 12px;font-size:13px}
  .diverge b{color:#5a4310}
  .capture-wrap{background:#fff;border:1px solid #e2e6e3;border-radius:10px;padding:16px}
  .capture{position:relative;display:inline-block;line-height:0;max-width:100%}
  /* 2x the stage-A thumbnail: the photo above the flow is 600px, the card is 300px */
  .capture img{display:block;max-width:600px;max-height:600px;width:auto;height:auto;border-radius:5px}
  .capture svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
  .clegend{margin-top:12px;font-size:11px;color:#5b635e;display:flex;gap:16px;flex-wrap:wrap;align-items:center}
  .clegend .k{display:inline-flex;align-items:center;gap:5px}
  .clegend .sw{width:11px;height:11px;border-radius:2px;border:1px solid #999;display:inline-block}
  .clegend .dim{opacity:.45}
  h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:#41604f;margin:28px 0 12px;
     border-bottom:2px solid #dfe6e1;padding-bottom:6px}
  #chart{background:#fff;border:1px solid #e2e6e3;border-radius:10px;padding:10px;overflow:auto}
  #chart svg{display:block}
  .nodebox{border-radius:8px;border:2px solid #2c5c46;background:#fff;padding:8px 10px;font-size:11px}
  .nodebox .nl{font-weight:700;color:#173d2c;font-size:12px}
  .nodebox.off{border-color:#c9cfcb;background:#f4f5f4;color:#9aa19c}
  .nodebox.off .nl{color:#9aa19c}
  .scard{display:grid;grid-template-columns:52px 1fr 322px;gap:16px;align-items:start;
         background:#fff;border:1px solid #e2e6e3;border-radius:10px;padding:14px 16px;margin:0 0 12px}
  /* A process that does not apply is GREYED in the flowchart but HIDDEN here --
     the stage cards describe one pipeline on one capture at a time. */
  .scard.off{display:none}
  .sletter{width:44px;height:44px;border-radius:50%;background:#173d2c;color:#fff;
           display:flex;align-items:center;justify-content:center;font-size:19px;font-weight:700}
  .scard.off .sletter{background:#a9b2ac}
  .sname{font-weight:700;font-size:15px}
  .ssummary{margin-top:5px;color:#333}
  /* what THIS pipeline does at this stage -- the three differ here, not in the list */
  .svar{margin-top:7px;font-size:12px;background:#eef4ef;border-left:3px solid #2c5c46;
        padding:6px 9px;border-radius:0 5px 5px 0;color:#1c3b2c}
  .svar:empty{display:none}
  .schips{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap}
  .chip{font-size:10px;border-radius:4px;padding:2px 7px}
  .chip.on{background:#e0eee6;color:#1c5136;border:1px solid #a9cdb8}
  .snote{margin-top:7px;font-size:12px;color:#6a736e}
  .svisual{border:2px dashed #c2b48a;border-radius:8px;min-height:132px;background:#fdfaf0;
           display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:10px}
  /* Proportional thumbnail, fitted to a 300x300 box: landscape shots render 300x225,
     portrait shots 225x300. A literal 300px width would make the portrait majority
     (30 of 40 sampled) 300x400 and break the 300px height cap, so the cap governs. */
  .svisual img.thumb{display:block;width:auto;height:auto;max-width:300px;max-height:300px;
                     border-radius:5px;box-shadow:0 1px 4px rgba(0,0,0,.16)}
  .vnote{font-size:10px;color:#9a8c5c;margin-top:6px}
  .vlabel{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#8a7b46;font-weight:700}
  .vhint{font-size:11px;color:#9a8c5c;margin-top:6px}
  /* stage E visual: Image | Random sample, pixel values from the working array */
  .ehead{font-size:11px;color:#6b5b2e;font-weight:600;margin:0 0 10px}
  .ecols{display:flex;gap:12px;align-items:center;justify-content:center}
  .ecol{display:flex;flex-direction:column;align-items:center;gap:7px}
  .etitle{font-size:9px;letter-spacing:.05em;text-transform:uppercase;color:#8a7b46;font-weight:700}
  .eloc{position:relative;line-height:0}
  .eloc img{width:92px;height:auto;border-radius:4px;display:block}
  .eloc svg{position:absolute;inset:0;width:100%;height:100%}
  .egrid{display:grid;grid-template-columns:repeat(12,12px);gap:1px;background:#fff;
         border:1px solid #cfc8b4;line-height:0}
  .ecell{position:relative;width:12px;height:12px}
  .ecell.ring{outline:2px solid #b35c00;outline-offset:-2px;z-index:2}
  .ebadge{position:absolute;top:0;left:1px;font-size:8px;font-weight:700;color:#fff;
          background:rgba(0,0,0,.62);border-radius:6px;padding:0 3px;line-height:11px}
  .echips{margin-top:9px;display:flex;flex-direction:column;gap:4px;align-items:center}
  .echip{font-size:9.5px;background:#fff;border:1px solid #ddd6c4;border-radius:5px;
         padding:2px 6px;color:#4a4438}
  .echip .n{display:inline-flex;width:12px;height:12px;border-radius:50%;background:#b35c00;
            color:#fff;align-items:center;justify-content:center;font-size:8px;margin-right:3px;vertical-align:-2px}
  /* stage H visual: cropped photo showing the applied ROIs, with margin */
  .ecrop{position:relative;overflow:hidden;border-radius:5px;line-height:0;
         border:1px solid #111;box-sizing:border-box}
  /* the ROI-crop plate: a contrasting backdrop with a margin ring, instead
     of a border -- a border frames a square but never lifts a WHITE patch off
     the card; the dark plate contrasts with every patch colour */
  .ecrop.eplate{border:0;background:#443f38}
  /* left/top pinned: an abs-positioned img with auto offsets lands at its static
     position (~66px right here), which shifted every crop and cut off ROI edges */
  .ecrop img{position:absolute;left:0;top:0}
  .ecrop svg{position:absolute;left:0;top:0}
  /* reduction visuals (J/K/L/M): histogram bars, box colours, result square */
  .hrow{display:flex;flex-direction:column;gap:9px;align-items:flex-start;width:100%}
  .hbars{display:flex;gap:10px;align-items:flex-end;min-height:82px;padding-top:14px}
  .hbar{position:relative;border-radius:3px 3px 0 0;flex:none}
  .hbar.pick{outline:2px solid #173d2c;outline-offset:1px}
  .hx{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
  .htag{position:absolute;top:-14px;left:0;font-size:8.5px;font-weight:700;white-space:nowrap}
  .hbar.pick .htag{color:#173d2c}
  .hbar.drop .htag{color:#b35c00}
  .hswatch{display:flex;gap:3px;align-items:center;flex-wrap:wrap}
  .sw24{width:15px;height:15px;border-radius:2px;display:inline-block;border:1px solid #d5d0c2}
  .sw24.cent{outline:2px solid #173d2c;outline-offset:1px}
  .hlab{font-size:9px;color:#6b5b2e;font-weight:700}
  .hres{display:flex;flex-direction:column;gap:5px;align-items:flex-start}
  .hval{font-size:9px;color:#6b5b2e;font-weight:700}
  .dcv{width:100%;height:auto;display:block}
  .bcell{width:97px;display:flex;flex-direction:column;gap:4px}
  .bimg{width:97px;height:72px;object-fit:cover;border-radius:6px;display:block;border:1px solid #d5d0c2}
  .btr{display:flex;justify-content:space-between;gap:12px;width:100%}
  .wbrow{display:flex;align-items:center;gap:10px}
  .wbsq{width:82px;display:flex;flex-direction:column;gap:3px;align-items:center}
  .wbsq .rsq{width:32px;height:32px}
  .wblight{width:52px;font-size:7px;color:#4a3f21;font-weight:700;text-align:center;margin-bottom:12px;font-family:ui-monospace,Menlo,monospace}
  .wbarrow{width:84px;height:32px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px}
  .wbarrow.sm{width:26px}
  .wbarrow .hval{font-size:7px}
  .wbarrowline{width:92%;height:2px;background:#6b5b2e;position:relative;margin-bottom:13px}
  .wbsq .hval{font-size:7px}
  .wbsq .hlab{font-size:8px}
  .wbarrowline{width:56px;height:2px;background:#6b5b2e;position:relative}
  .wbarrowline::after{content:'';position:absolute;right:-1px;top:-3px;border-left:7px solid #6b5b2e;border-top:4px solid transparent;border-bottom:4px solid transparent}
  .rsq{width:34px;height:34px;border-radius:5px;border:1px solid #cfc8b4}
  .hcap{font-size:10.5px;color:#8a7b46;margin-top:8px}
  table.sbs{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e6e3;border-radius:10px;overflow:hidden}
  table.sbs th,table.sbs td{border-bottom:1px solid #eef0ef;padding:9px 12px;text-align:left;vertical-align:top;font-size:13px}
  table.sbs thead th{background:#173d2c;color:#fff;font-size:12px}
  table.sbs tbody tr:nth-child(even){background:#fafbfa}
  table.sbs tbody th{width:190px;font-weight:600;background:#f4f7f5}
  .foot{margin-top:10px;font-size:11px;color:#7d857f}
</style></head><body>
<header>
  <h1>Soil colour pipelines &mdash; stage by stage</h1>
  <div class="sub">Every stage is checked against <code>run_eval.py</code>; routes not taken are greyed in the flow and omitted from the stages.</div>
  <div class="pick">
    <div><label for="startSel">Process beginning</label><select id="startSel">
      <option value="raw">RAW photo</option>
      <option value="post" selected>Normal photo</option>
      <option value="file">File selection</option>
    </select></div>
    <div><label for="fileSel">Photo (registry)</label><select id="fileSel"></select></div>
    <div><label for="pipeSel">Pipeline</label><select id="pipeSel">
      <option value="production" selected>production</option>
      <option value="candidate">candidate</option>
      <option value="candidate plus">candidate plus</option>
    </select></div>
    <div><label for="refSel">Reference</label><select id="refSel"></select></div>
    <div><label for="stateSel">Soil state</label><select id="stateSel"></select></div>
  </div>
</header>
<div class="wrap">
  __BANNER__
  __DIVERGE__
  <h2>What the user captured</h2>
  <div class="capture-wrap">
    <div class="capture" id="capture">
      <img id="capImg" alt="the selected photo with its annotated regions">
      <svg id="capSvg" preserveAspectRatio="xMidYMid meet"></svg>
    </div>
    <div class="clegend" id="capLegend"></div>
  </div>
  <h2>Flow</h2>
  <div id="chart"></div>
  <h2>Stages</h2>
  <div id="cards">__CARDS__</div>
  <h2>Side by side &mdash; what differs between the three</h2>
  __SBS__
  <div class="foot">Stage letters, names and summaries follow
    <code>docs/pipeline-flowcharts.md</code>. Per-stage visuals are reserved and will be
    filled in one at a time. Measured numbers are from the eval run of 2026-12-18.</div>
</div>
<script>__DAGRE__</script>
<script>
const STAGES = __STAGES__;
const EDGES  = __EDGES__;
const CROPS  = __CROPS__;
const REGISTRY = __REGISTRY__;
const REF_OPTS = __REFOPTS__;   // reference label -> the ROI types it selects
const VARIANTS = __VARIANTS__; // stage id -> {pipeline: what that pipeline does here}
const IDEALS   = __IDEALS__;   // reference type -> ideal RGB (roi_types.json)

// ---- pickers -------------------------------------------------------------
const fileSel = document.getElementById('fileSel');
REGISTRY.forEach((r, i) => {
  const o = document.createElement('option');
  o.value = i;
  o.textContent = `${r.filename}  ·  ${r.source.toUpperCase()}  ·  ${r.id} ${r.state}`;
  fileSel.appendChild(o);
});
const pipeSel = document.getElementById('pipeSel');
const refSel = document.getElementById('refSel');
const stateSel = document.getElementById('stateSel');
const startSel = document.getElementById('startSel');

function currentSource() { return REGISTRY[fileSel.value].source; }
function currentPipe()   { return pipeSel.value; }

// Reference and Soil-state options are per photo: a reference is offered only if the
// user actually annotated one here, and a state only if a soil ROI carries it.
function fillSelect(sel, options, placeholder) {
  const prev = sel.value;
  sel.innerHTML = '';
  if (!options.length) {
    const o = document.createElement('option');
    o.value = ''; o.textContent = placeholder;
    sel.appendChild(o);
    sel.disabled = true;
    return '';
  }
  sel.disabled = false;
  options.forEach(v => {
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    sel.appendChild(o);
  });
  if (options.includes(prev)) sel.value = prev;
  return sel.value;
}

// ---- what the user captured: the photo at 2x with soil + reference ROIs ----
function drawB() {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualB');
  if (!el) return;
  const bt = rec.btrio;
  if (!bt || bt.error || !bt.m) {
    el.innerHTML = '<div class="vhint">the RAW route decodes DNG captures</div>';
    return;
  }
  const p = bt.px;
  const img = (f, cap) =>
    `<div class="bcell"><img class="bimg" src="crops/${f}"><div class="hlab">${cap}</div></div>`;
  const row = (k, val) =>
    `<div class="btr"><span class="hlab">${k}</span><span class="hval">${val}</span></div>`;
  el.innerHTML =
    `<div class="ecols" style="gap:7px;align-items:flex-start">`
    + img(bt.m, 'Bayer mosaic')
    + img(bt.l, 'linear light (brightened)')
    + img(bt.s, 'sRGB')
    + `</div>`
    + `<div class="hrow" style="margin-top:9px">`
    + row('Bayer mosaic', p.mosaic.toFixed(2))
    + row('linear light', `(${p.linear.map(x => x.toFixed(2)).join(', ')})`)
    + row('sRGB', `(${p.srgb.join(', ')})`)
    + `</div>`
    + `<div class="hlab" style="margin-top:5px">one pixel tracked through the stages; `
    + `the middle image is brightened for display only \u2014 a darker pixel would clip `
    + `to 0 in the mosaic and stay 0</div>`;
}

function drawCapture() {
  const rec = REGISTRY[fileSel.value];
  const img = document.getElementById('capImg');
  const svg = document.getElementById('capSvg');
  const legend = document.getElementById('capLegend');
  if (!img || !svg) return;
  img.src = rec.thumb || '';
  img.title = rec.filename;
  svg.setAttribute('viewBox', `0 0 ${Math.max(1, rec.w)} ${Math.max(1, rec.h)}`);
  const wantRef = refSel.value, wantState = stateSel.value;
  // Thin but distinct boundaries: reference ROIs black, soil ROIs white (temporary
  // scheme). Stroke widths are in IMAGE units -- /300 keeps them ~2px on screen at the
  // 600px capture width. The two colours sit on their natural contrast: cards are
  // light (black reads), soil is dark (white reads).
  const sw = Math.max(rec.w, rec.h) / 300;
  const poly = (pts, color) => {
    const d = pts.map(p => `${p.x},${p.y}`).join(' ');
    return `<polygon points="${d}" fill="none" stroke="${color}"
        stroke-width="${sw}" stroke-linejoin="round"/>`;
  };
  // ONLY the ROIs the user selected: the chosen reference's patches and the chosen
  // soil state's regions. Everything else stays off the picture.
  const types = REF_OPTS[wantRef] || [];
  let s = '';
  rec.refs.forEach(r => { if (types.indexOf(r.type) >= 0) s += poly(r.pts, '#000'); });
  rec.soils.forEach(r => { if (r.state === wantState) s += poly(r.pts, '#fff'); });
  svg.innerHTML = s;

  const groups = [];
  types.forEach(t => {
    groups.push({ text: types.length > 1 ? wantRef + ' \u2014 ' + t : wantRef, color: '#000' });
  });
  rec.soils.filter(x => x.state === wantState).forEach(r => {
    groups.push({ text: 'Soil ' + (r.name || '?') + ' (' + wantState + ')', color: '#fff' });
  });
  legend.innerHTML = groups.map(g =>
    `<span class="k"><span class="sw" style="background:${g.color}"></span>${g.text}</span>`
  ).join('') || '<span class="dim">nothing selected to draw</span>';
}

// ---- does a stage apply to this capture on this pipeline? -------------------
// ---- where does the process begin? -----------------------------------------
// The process beginning decides which photos the picker offers -- not the other
// way round: "RAW photo" lists .dng captures, "Normal photo" lists .jpg/.heic,
// "File selection" lists everything. Production never runs the RAW route, so that
// option is disabled there.
function startValidity() {
  return { raw: currentPipe() !== 'production', post: true, file: true };
}
function syncStart() {
  const ok = startValidity();
  [...startSel.options].forEach(o => { o.disabled = !ok[o.value]; });
  if (ok[startSel.value]) return;
  startSel.value = ok.post ? 'post' : 'file';
}

function startFiles() {
  const s = startSel.value;
  return REGISTRY.map((r, i) => [r, i]).filter(([r]) =>
    s === 'file' || (s === 'raw' ? r.source === 'raw' : r.source === 'post'));
}
function fillFiles() {
  const want = fileSel.value;
  const avail = startFiles();
  fileSel.innerHTML = '';
  avail.forEach(([r, i]) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = `${r.filename}  \u00b7  ${r.source.toUpperCase()}  \u00b7  ${r.id} ${r.state}`;
    fileSel.appendChild(o);
  });
  if (avail.some(([, i]) => String(i) === want)) fileSel.value = want;
  else if (avail.length) fileSel.value = String(avail[0][1]);
}

// ---- stage E visual: the working array as a grid of real pixels -------------
// s.cells values are sampled at generation time from the working array itself
// (see collect_esamples) -- the numbers the harness measures.
function drawE() {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualE');
  if (!el) return;
  const s = rec.esample;
  if (!s) {
    el.innerHTML = '<div class="vhint">pixel sample unavailable for this photo</div>';
    return;
  }
  const labels = [[2, 3], [5, 5], [9, 8]].map(([r, c], i) => ({
    n: i + 1, r, c, y: s.y0 + r, x: s.x0 + c, rgb: s.cells[r][c],
  }));
  let grid = '';
  for (let r = 0; r < s.cells.length; r++) {
    for (let c = 0; c < s.cells[r].length; c++) {
      const lab = labels.find(l => l.r === r && l.c === c);
      grid += `<div class="ecell${lab ? ' ring' : ''}" style="background:rgb(${s.cells[r][c].join(',')})">`
           + (lab ? `<span class="ebadge">${lab.n}</span>` : '') + '</div>';
    }
  }
  const sw = rec.w / 46;   // ~2px on screen at the 92px locator width
  const chips = labels.map(l =>
    `<span class="echip"><span class="n">${l.n}</span>array[${l.y}][${l.x}] = ` +
    `<b>(${l.rgb.join(', ')})</b></span>`).join('');
  el.innerHTML =
    `<div class="ehead">Image is a ${s.H} \u00d7 ${s.W} array of pixels, each ` +
    `represented by 3 RGB values.</div>` +
    `<div class="ecols">` +
      `<div class="ecol"><div class="etitle">Image</div>` +
        `<div class="eloc"><img src="${rec.thumb}" alt="the selected photo">` +
          `<svg viewBox="0 0 ${rec.w} ${rec.h}">` +
            `<rect x="${s.x0}" y="${s.y0}" width="12" height="12" fill="none" ` +
              `stroke="#fff" stroke-width="${sw}"/>` +
            `<rect x="${s.x0}" y="${s.y0}" width="12" height="12" fill="none" ` +
              `stroke="#b35c00" stroke-width="${sw / 2}" stroke-dasharray="${sw * 2} ${sw * 1.5}"/>` +
          `</svg></div>` +
      `</div>` +
      `<div class="ecol"><div class="etitle">Random sample</div>` +
        `<div class="egrid">${grid}</div>` +
      `</div>` +
    `</div>` +
    `<div class="echips">${chips}</div>`;
}

// ---- stage F/G/H/I visuals: the marked regions --------------------------------
// F = the photo with BOTH marks and a margin (what the user drew: soil white,
// reference black). G/H/I show what the ROIs CONTAIN: the crop is made from the
// ROI itself -- only the pixels inside the polygons (the ones that move on to the
// next stage) are painted; everything else is transparent and the card shows
// through. H additionally removes the near-white pixels (>250 in all channels,
// the stage's own rule -- kept honest even when that removes little). I applies
// the harness's white balance (run_eval.correct / correct_gain_pairs: per-channel
// gain in linear light toward the ideals from roi_types.json; least-squares over
// anchors for grey+white). Measured anchors come from the display copy, so I's
// colours are indicative -- displayed VALUES elsewhere come from the working array.
function roiGroups() {
  const rec = REGISTRY[fileSel.value];
  const types = REF_OPTS[refSel.value] || [];
  const soils = rec.soils.filter(r => r.state === stateSel.value);
  const refs = rec.refs.filter(r => types.indexOf(r.type) >= 0);
  return [
    { title: 'Soil', color: '#fff',
      rois: soils.map(r => r.pts), keys: soils.map(r => r.name || 'soil') },
    { title: 'Reference', color: '#000',
      rois: refs.map(r => r.pts), keys: refs.map(r => r.type || 'ref') },
  ];
}

function groupBBox(rois) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  rois.forEach(pts => pts.forEach(p => {
    x0 = Math.min(x0, p.x); y0 = Math.min(y0, p.y);
    x1 = Math.max(x1, p.x); y1 = Math.max(y1, p.y);
  }));
  return { x0, y0, x1, y1 };
}

function s2l(c) { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }
function l2s(x) {
  x = Math.max(0, Math.min(1, x));
  return Math.round((x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055) * 255);
}

// one masked/transformed thumb per photo+selection+mode ('mask' | 'punch' | 'wb')
const xformCache = {};
function xformThumb(rec, mode, done) {
  const key = rec.filename + '|' + refSel.value + '|' + stateSel.value + '|' + mode;
  if (xformCache[key]) return xformCache[key];
  const img = new Image();
  img.onload = () => {
    const cv = document.createElement('canvas');
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const ctx = cv.getContext('2d');
    const s = cv.width / rec.w;                  // thumb px per image unit
    ctx.drawImage(img, 0, 0);
    const d = ctx.getImageData(0, 0, cv.width, cv.height);
    const px = d.data;

    // the polygon mask: only pixels inside a selected ROI survive
    const groups = roiGroups();
    const mc = document.createElement('canvas');
    mc.width = cv.width; mc.height = cv.height;
    const mctx = mc.getContext('2d');
    mctx.fillStyle = '#fff';
    groups.forEach(g => g.rois.forEach(pts => {
      mctx.beginPath();
      pts.forEach((p, i) => i ? mctx.lineTo(p.x * s, p.y * s) : mctx.moveTo(p.x * s, p.y * s));
      mctx.closePath(); mctx.fill();
    }));
    const md = mctx.getImageData(0, 0, mc.width, mc.height).data;

    // white-balance gain: measured on the in-polygon pixels of each anchor
    let lut = null;
    if (mode === 'wb') {
      const med = (type) => {
        const roi = rec.refs.find(x => x.type === type);
        if (!roi) return null;
        const cols = [[], [], []];
        const bb = groupBBox(roi.pts);
        for (let y = Math.floor(bb.y0 * s); y < Math.ceil(bb.y1 * s); y++) {
          for (let x = Math.floor(bb.x0 * s); x < Math.ceil(bb.x1 * s); x++) {
            const i = (y * cv.width + x) * 4;
            if (md[i + 3] === 0) continue;
            cols[0].push(px[i]); cols[1].push(px[i + 1]); cols[2].push(px[i + 2]);
          }
        }
        return cols.map(a => { a.sort((p, q) => p - q); return a[a.length >> 1]; });
      };
      const anchors = (REF_OPTS[refSel.value] || [])
        .filter(t => IDEALS[t]).map(t => [med(t), IDEALS[t]]).filter(a => a[0] && a[1]);
      const g = [1, 1, 1];
      if (anchors.length === 1) {
        for (let c = 0; c < 3; c++) g[c] = s2l(anchors[0][1][c]) / s2l(anchors[0][0][c]);
      } else if (anchors.length > 1) {
        for (let c = 0; c < 3; c++) {
          let num = 0, den = 0;
          anchors.forEach(a => {
            const mm = s2l(a[0][c]), ii = s2l(a[1][c]);
            num += mm * ii; den += mm * mm;
          });
          g[c] = den > 0 ? num / den : 1;
        }
      }
      lut = [[], [], []];
      for (let vv = 0; vv < 256; vv++)
        for (let c = 0; c < 3; c++) lut[c][vv] = l2s(g[c] * s2l(vv));
    }

    for (let i = 0; i < px.length; i += 4) {
      const blown = px[i] > 250 && px[i + 1] > 250 && px[i + 2] > 250;
      if (md[i + 3] === 0 || (mode === 'punch' && blown)) {
        px[i + 3] = 0;                            // outside the ROI, or dropped
      } else if (lut) {
        px[i] = lut[0][px[i]]; px[i + 1] = lut[1][px[i + 1]]; px[i + 2] = lut[2][px[i + 2]];
      }
    }
    ctx.putImageData(d, 0, 0);
    xformCache[key] = cv.toDataURL('image/png');
    done();
  };
  img.src = rec.thumb;
  return null;
}

// the exact-ROI crop: the cell IS the region -- no margin, no outline
function cropCell(rec, g, src, S) {
  if (!g.rois.length || !rec.thumb) {
    return `<div class="ecol"><div class="etitle">${g.title}</div>` +
           `<div class="vhint">no ROI selected</div></div>`;
  }
  const bb = groupBBox(g.rois);
  const cw = bb.x1 - bb.x0, ch = bb.y1 - bb.y0;
  const s = Math.min(S / ch, 170 / cw);          // common height, aspect width
  const dw = cw * s, dh = ch * s;
  return `<div class="ecol"><div class="etitle">${g.title}</div>` +
    `<div class="ecrop" style="width:${dw}px;height:${dh}px">` +
      `<img src="${src}" alt="${g.title} pixels" ` +
        `style="width:${rec.w * s}px;height:${rec.h * s}px;` +
        `margin-left:${-bb.x0 * s}px;margin-top:${-bb.y0 * s}px">` +
    `</div></div>`;
}

// F: both marks on the photo, with margin and outlines
function drawF() {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualF');
  if (!el) return;
  const cr = CROPS[rec.filename];
  const marked = roiGroups().filter(g => g.rois.length);
  if (!cr || !cr.region || !marked.length) {
    el.innerHTML = '<div class="vhint">no marks</div>';
    return;
  }
  const rx = cr.region[0], ry = cr.region[1], rw = cr.region[2], rh = cr.region[3], rfile = cr.region[4];
  const disp = Math.min(300 / rw, 258 / rh, 1.2);
  const dw = Math.round(rw * disp), dh = Math.round(rh * disp);
  const sw = Math.max(3, rw / 260);
  const polys = [].concat(...marked.map(g => g.rois.map(pts => {
    const dd = pts.map(p => `${p.x},${p.y}`).join(' ');
    return `<polygon points="${dd}" fill="none" stroke="${g.color === '#fff' ? '#000' : '#fff'}" stroke-opacity="0.55" stroke-width="${sw * 2.4}" stroke-linejoin="round"/>`
         + `<polygon points="${dd}" fill="none" stroke="${g.color}" stroke-width="${sw}" stroke-linejoin="round"/>`;
  }))).join('');
  el.innerHTML =
    `<div class="ecrop" style="width:${dw}px;height:${dh}px">`
    + `<img src="crops/${rfile}" style="width:${dw}px;height:${dh}px">`
    + `<svg width="${dw}" height="${dh}" viewBox="${rx} ${ry} ${rw} ${rh}">${polys}</svg>`
    + `</div>`;
}

function gGroups() {
  // stage G shows exactly the pixel piles that move on: the soil, plus ONE pile
  // per reference patch. Candidate plus fits the grey and white patches TOGETHER
  // (multi-point white balance), so both crops must be visible here.
  const rec = REGISTRY[fileSel.value];
  const types = REF_OPTS[refSel.value] || [];
  const soils = rec.soils.filter(r => r.state === stateSel.value);
  const nameOf = t => t === 'WhiBal (Gray)' ? 'Grey reference'
    : t === 'WhiBal (White)' ? 'White reference' : t;
  const refs = types.map(t => rec.refs.find(x => x.type === t)).filter(Boolean);
  return [
    { title: 'Soil', color: '#fff',
      rois: soils.map(r => r.pts), keys: soils.map(r => r.name || 'soil') },
    ...refs.map(r => ({ title: nameOf(r.type), color: '#000',
      rois: [r.pts], keys: [r.type] })),
  ];
}

function drawG() {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualG');
  if (!el) return;
  const gr = gGroups();
  const soilCell = `<div class="ecol"><div class="etitle">Soil</div>`
    + groupCropHtml(rec, gr[0], 'punch', null, 112, 112) + `</div>`;
  const refCells = gr.slice(1).map(g =>
    `<div class="ecol"><div class="etitle">${g.title}</div>`
    + groupCropHtml(rec, g, 'punch', null, 112, 112) + `</div>`).join('');
  el.innerHTML = `<div class="ecols" style="gap:12px;align-items:flex-start">`
    + soilCell
    + `<div class="ecols" style="flex-direction:column;gap:11px;align-items:center">${refCells}</div>`
    + `</div>`;
}



function drawWB(vid, forceSingle) {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visual' + vid);
  if (!el) return;
  const g = wbGains(rec, forceSingle);
  const cells = roiGroups().map((grp, i) =>
    `<div class="ecol"><div class="etitle">${grp.title}</div>`
    + groupCropHtml(rec, grp, 'wb', 'wbf-' + vid + '-' + i) + `</div>`).join('');
  el.innerHTML = wbFilterSvg('wbf-' + vid + '-0', g) + wbFilterSvg('wbf-' + vid + '-1', g)
    + `<div class="ecols" style="gap:22px">${cells}</div>`;
}


// ---- stage I visual: the two pixel clouds that flow on ----------------------

// ---- stages J/K/L/M: the reduction, three rows ------------------------------
// row 1: median-cut(5) histogram (bars sized by count) with the box identified
//        (largest \u2713 for production, darkest \u2715 discarded for candidate)
// row 2: that box's colours, with its centroid identified
// row 3: the remaining colour as a square -- the real reducer's output
function drawReduction(vid, which, mode) {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visual' + vid);
  if (!el) return;
  const key = which === 'soil'
    ? ((rec.soils.find(r => r.state === stateSel.value) || {}).name)
    : ((REF_OPTS[refSel.value] || []).map(t => rec.refs.find(x => x.type === t)).find(Boolean) || {}).type;
  const st = (rec.roistats || {})[key];
  if (!st || !st.boxes || !st.boxes.length) {
    el.innerHTML = '<div class="vhint">no pixels to reduce</div>';
    return;
  }
  const boxes = st.boxes.map((b, i) => ({ count: b.count, centroid: b.centroid, sample: b.sample, i: i }));
  const lum = b => 0.2126 * b.centroid[0] + 0.7152 * b.centroid[1] + 0.0722 * b.centroid[2];
  const largest = boxes.reduce((a, b) => b.count > a.count ? b : a);
  const darkest = boxes.reduce((a, b) => lum(b) < lum(a) ? b : a);
  const marked = mode === 'prod' ? largest : darkest;
  const maxCount = Math.max.apply(null, boxes.map(b => b.count));
  const row1 = boxes.slice().sort((a, b) => lum(a) - lum(b)).map(b => {
    const hgt = Math.max(10, Math.round(66 * b.count / maxCount));
    const isMark = b.i === marked.i;
    const tag = isMark ? `<span class="htag">${mode === 'prod' ? '\u2713 most pixels' : 'discarded'}</span>` : '';
    const x = isMark && mode !== 'prod'
      ? `<svg class="hx" viewBox="0 0 10 10" preserveAspectRatio="none"><path d="M1 1 L9 9 M9 1 L1 9" stroke="#8c2f1b" stroke-width="1.4" fill="none"/></svg>` : '';
    return `<div class="hbar${isMark && mode === 'prod' ? ' pick' : ''}" `
      + `style="width:30px;height:${hgt}px;background:rgb(${b.centroid.map(Math.round).join(',')})">${tag}${x}</div>`;
  }).join('');
  const pool = mode === 'prod' ? marked.sample
    : [].concat.apply([], boxes.filter(b => b.i !== darkest.i).map(b => b.sample));
  const avg = mode === 'prod' ? (st.prodResult || marked.centroid) : st.candResult;
  const sw = pool.slice().sort((a, b) =>
    (0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]) - (0.2126 * b[0] + 0.7152 * b[1] + 0.0722 * b[2]))
    .map(px => `<span class="sw24" style="background:rgb(${px.join(',')})"></span>`).join('');
  const avgLbl = mode === 'prod' ? 'average of the dominant group' : 'average of the remaining colours';
  el.innerHTML =
    `<div class="hrow">`
    + `<div class="hbars">${row1}</div>`
    + `<div class="hswatch">${sw}</div>`
    + `<div class="hres"><span class="hlab">${avgLbl}</span>`
    + `<span class="rsq" style="background:rgb(${(avg || []).join(',')})"></span>`
    + `<span class="hval">(${(avg || []).join(', ')})</span></div>`
    + `</div>`;
}
function drawH() { drawReduction('H', 'soil', 'prod'); }
function drawI() { drawReduction('I', 'ref', 'prod'); }
function drawJ() { drawReduction('J', 'soil', 'cand'); }
function drawK() { drawReduction('K', 'ref', 'cand'); }

// ---- stages N/O visual: the pair after each white balance -------------------
function drawL() {
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualL');
  if (!el) return;
  // One chart per row. The flat line under the curve IS linear light (labelled at
  // its end, drawn in the colour being decoded, as are the curve and its landing
  // points). sRGB numbers always sit ABOVE the flat line, light numbers BELOW it;
  // a band-grid collision engine keeps every number clear of lines and other
  // numbers, with a thin leader line when it must move away. CONCRETE colours
  // only -- theme-variable strokes resolve to `none` outside the app frame.
  const FG = '#4a3f21', DROP = '#a89e88', LEAD = '#b3a992';
  const mode = currentPipe() === 'production' ? 'prodResult' : 'candResult';
  const soilKey = (rec.soils.find(r => r.state === stateSel.value) || {}).name;
  const refKey = (REF_OPTS[refSel.value] || []).map(t => rec.refs.find(x => x.type === t))
    .filter(Boolean).map(r => r.type)[0];
  const rows = [['Soil', ((rec.roistats || {})[soilKey] || {})[mode]],
                ['Reference', ((rec.roistats || {})[refKey] || {})[mode]]];
  const chart = (rgb) => {
    const W = 306, H = 122, ML = 10, MB = 28, MT = 20, MR = 52;
    const Y0 = H - MB;
    const X = L => ML + L * (W - ML - MR);
    const Y = val => Y0 - (val / 255) * (Y0 - MT);
    const curve = [];
    for (let i = 0; i <= 36; i++) { const L = i / 36; curve.push([X(L), Y(srgbEnc(L))]); }
    const col = `rgb(${rgb.map(Math.round).join(',')})`;
    const pts = rgb.map(val => { const L = srgbLin(val); return { L: L, val: val, x: X(L), y: Y(val) }; });
    const obs = [[ML, Y0, W - MR, Y0]];
    for (let i = 1; i < curve.length; i++) obs.push([curve[i - 1][0], curve[i - 1][1], curve[i][0], curve[i][1]]);
    pts.forEach(p => obs.push([p.x, p.y, p.x, Y0]));
    const cross = (x1, y1, x2, y2, x3, y3, x4, y4) => {
      const d1 = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1);
      const d2 = (x2 - x1) * (y4 - y1) - (y2 - y1) * (x4 - x1);
      const d3 = (x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3);
      const d4 = (x4 - x3) * (y2 - y3) - (y4 - y3) * (x2 - x3);
      return ((d1 > 0) !== (d2 > 0)) && ((d3 > 0) !== (d4 > 0));
    };
    const segHit = (s, r) => {
      const a = r[0], b = r[1], c = r[2], d = r[3];
      const inR = (x, y) => x >= a && x <= c && y >= b && y <= d;
      if (inR(s[0], s[1]) || inR(s[2], s[3])) return true;
      return cross(s[0], s[1], s[2], s[3], a, b, c, b) || cross(s[0], s[1], s[2], s[3], c, b, c, d)
          || cross(s[0], s[1], s[2], s[3], c, d, a, d) || cross(s[0], s[1], s[2], s[3], a, d, a, b);
    };
    // the two dimension labels at the ends of their lines are obstacles too
    const placed = [
      [W - MR + 4, Y0 - 8, W - 1, Y0 + 3],     // linear light
      [W - MR + 4, MT - 8, W - 1, MT + 3],     // sRGB
    ];
    const free = r => !obs.some(s => segHit(s, r)) && !placed.some(q =>
      !(r[2] <= q[0] || r[0] >= q[2] || r[3] <= q[1] || r[1] >= q[3]));
    const candList = (kind) => {
      const dys = kind === 'up' ? [-6, -13, -22] : [6, 13, 22];
      const dxs = [0, 8, -8, 16, -16, 26, -26, 38, -38, 52, -52, 68, -68, 86, -86, 106, -106, 130, -130];
      const out = [];
      dys.forEach(dy => dxs.forEach(dx => out.push([dx, dy])));
      out.sort((a, b) => (Math.abs(a[0]) + Math.abs(a[1]) * 1.4) - (Math.abs(b[0]) + Math.abs(b[1]) * 1.4));
      return out;
    };
    const put = (px, py, text, kind) => {
      const w = text.length * 4.4 + 3;
      const cands = candList(kind);
      for (const cd of cands) {
        const dx = cd[0], dy = cd[1];
        const anchor = dx >= 0 ? 'start' : 'end';
        const tx = px + dx + (dx >= 0 ? 2 : -2), ty = py + dy;
        if ((kind === 'up' && ty > Y0 - 5) || (kind === 'down' && ty < Y0 + 5)) continue;
        const x0 = anchor === 'start' ? tx : tx - w;
        const r = [x0 - 2, ty - 8, x0 + w + 2, ty + 3];
        if (r[0] >= 1 && r[2] <= W - 1 && r[1] >= 1 && r[3] <= H - 1 && free(r)) {
          placed.push(r);
          const leader = (Math.abs(dx) + Math.abs(dy)) > 22
            ? `<line x1="${px.toFixed(1)}" y1="${py.toFixed(1)}" x2="${(tx + (anchor === 'start' ? -2 : 2)).toFixed(1)}" y2="${(ty - 2).toFixed(1)}" stroke="${LEAD}" stroke-width="0.6"/>` : '';
          return leader + `<text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="${anchor}" font-size="8" fill="${FG}">${text}</text>`;
        }
      }
      return `<text x="${(px + 8).toFixed(1)}" y="${(kind === 'up' ? Y0 - 12 : Y0 + 12).toFixed(1)}" font-size="8" fill="${FG}">${text}</text>`;
    };
    const cpts = curve.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    const marks = pts.map(p =>
      `<line x1="${p.x.toFixed(1)}" y1="${p.y.toFixed(1)}" x2="${p.x.toFixed(1)}" y2="${Y0}" stroke="${DROP}" stroke-width="0.8"/>`
      + `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="2.4" fill="${col}" stroke="#fff" stroke-width="0.6"/>`
      + `<circle cx="${p.x.toFixed(1)}" cy="${Y0}" r="2" fill="${col}" stroke="#fff" stroke-width="0.5"/>`).join('');
    const nums = pts.map(p => put(p.x, p.y, String(Math.round(p.val)), 'up')).join('')
      + pts.map(p => put(p.x, Y0, p.L.toFixed(2), 'down')).join('');
    const l = rgb.map(srgbLin);
    return `<div class="hval" style="margin-bottom:3px">(${rgb.map(Math.round).join(', ')}) \u2192 (${l.map(x => x.toFixed(2)).join(', ')})</div>`
      + `<svg class="dcv" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`
      + `<line x1="${ML}" y1="${Y0}" x2="${W - MR}" y2="${Y0}" stroke="${col}" stroke-width="1.6"/>`
      + `<polyline points="${cpts}" fill="none" stroke="rgba(255,255,255,0.6)" stroke-width="3.6"/>`
      + `<polyline points="${cpts}" fill="none" stroke="${col}" stroke-width="2"/>`
      + marks + nums
      + `<text x="${W - MR + 5}" y="${MT + 3}" font-size="8" fill="${FG}">sRGB</text>`
      + `<text x="${W - MR + 5}" y="${Y0 + 2.5}" font-size="8" fill="${FG}">linear light</text>`
      + `</svg>`;
  };
  el.innerHTML = rows.map(pr =>
    `<div class="etitle" style="margin-top:${pr[0] === 'Soil' ? 0 : 12}px">${pr[0]}</div>`
    + (pr[1] ? chart(pr[1]) : '<div class="vhint">no colour</div>')).join('');
}

function drawM() {
  // the white-balance math standing alone in one domain: every number here is an
  // amount of LIGHT (the decode stage did the decoding), so the arithmetic closes
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualM');
  if (!el) return;
  const mode = currentPipe() === 'production' ? 'prodResult' : 'candResult';
  const soilKey = (rec.soils.find(r => r.state === stateSel.value) || {}).name;
  const refKey = (REF_OPTS[refSel.value] || []).map(t => rec.refs.find(x => x.type === t))
    .filter(Boolean).map(r => r.type)[0];
  const rs = (rec.roistats || {})[refKey] || {};
  const ss = (rec.roistats || {})[soilKey] || {};
  const refP = rs[mode], refK = IDEALS[refKey], soilP = ss[mode];
  if (!refP || !refK || !soilP) {
    el.innerHTML = '<div class="vhint">no reduced colours</div>';
    return;
  }
  const g = [0, 1, 2].map(c =>
    Math.max(0, Math.min(2.2, srgbLin(refK[c]) / Math.max(1e-6, srgbLin(refP[c])))));
  const lRefP = refP.map(srgbLin), lRefK = refK.map(srgbLin);
  const lSoilP = soilP.map(srgbLin), lSoilO = lSoilP.map((x, c) => g[c] * x);
  const soilOut = [0, 1, 2].map(c => Math.round(srgbEnc(lSoilO[c])));
  const gainLbl = '\u00d7(' + g.map(x => x.toFixed(2)).join(', ') + ')';
  const sq = (col, lab, l) =>
    `<div class="wbsq"><span class="hlab">${lab}</span>`
    + `<span class="rsq" style="background:rgb(${col.map(Math.round).join(',')})"></span>`
    + `<span class="hval">(${l.map(x => x.toFixed(2)).join(', ')})</span></div>`;
  const conn = `<div class="wbarrow"><span class="hval">${gainLbl}</span><div class="wbarrowline"></div></div>`;
  el.innerHTML =
    `<div class="hrow">`
    + `<div class="etitle">Reference</div>`
    + `<div class="wbrow">${sq(refP, 'Perceived', lRefP)}${conn}${sq(refK, 'Known', lRefK)}</div>`
    + `<div class="etitle" style="margin-top:9px">Soil</div>`
    + `<div class="wbrow">${sq(soilP, 'Perceived', lSoilP)}${conn}${sq(soilOut, 'Measured', lSoilO)}</div>`
    + `</div>`;
}

function drawN() {
  // Multi-point white balance: ONE best-fit correction shared by all card
  // patches. Same grammar as the single-point visual -- amounts of light,
  // factors on the arrows -- but the honest difference: one correction fitted to
  // two targets cannot land both exactly, and on real cards the patches often
  // PULL AGAINST each other (one demands dimming, the other brightening), so the
  // landings can sit well off their targets. The numbers show it; the targets are
  // stated underneath. The soil gets the very same factors.
  const rec = REGISTRY[fileSel.value];
  const el = document.getElementById('visualN');
  if (!el) return;
  const mode = currentPipe() === 'production' ? 'prodResult' : 'candResult';
  const soilKey = (rec.soils.find(r => r.state === stateSel.value) || {}).name;
  const nameOf = t => t === 'WhiBal (Gray)' ? 'Grey reference'
    : t === 'WhiBal (White)' ? 'White reference' : t;
  const anchors = (REF_OPTS[refSel.value] || [])
    .map(t => rec.refs.find(x => x.type === t)).filter(Boolean)
    .map(rf => {
      const st = (rec.roistats || {})[rf.type] || {};
      return { name: nameOf(rf.type), m: st[mode], v: IDEALS[rf.type] };
    }).filter(a => a.m && a.v);
  const soilP = ((rec.roistats || {})[soilKey] || {})[mode];
  if (!anchors.length || !soilP) {
    el.innerHTML = '<div class="vhint">no fixed-target card here</div>';
    return;
  }
  const g = wbGains(rec, false);          // the least-squares fit over ALL anchors
  const gainLbl = '\u00d7(' + g.map(x => x.toFixed(2)).join(', ') + ')';
  const sq = (col, lab, l) =>
    `<div class="wbsq"><span class="hlab">${lab}</span>`
    + `<span class="rsq" style="background:rgb(${col.map(Math.round).join(',')})"></span>`
    + `<span class="hval">(${l.map(x => x.toFixed(2)).join(', ')})</span></div>`;
  const conn = `<div class="wbarrow"><span class="hval">${gainLbl}</span><div class="wbarrowline"></div></div>`;
  const refRows = anchors.map((a, i) => {
    const lp = a.m.map(srgbLin);
    const ll = lp.map((x, c) => g[c] * x);
    return `<div class="etitle" style="margin-top:${i === 0 ? 0 : 10}px">${a.name}</div>`
      + `<div class="wbrow">${sq(a.m, 'Perceived', lp)}${conn}${sq(ll.map(srgbEnc), 'Lands', ll)}</div>`;
  }).join('');
  const lSoilP = soilP.map(srgbLin), lSoilO = lSoilP.map((x, c) => g[c] * x);
  const targets = anchors.map(a =>
    `${a.name.split(' ')[0].toLowerCase()} (${a.v.map(x => srgbLin(x).toFixed(2)).join(', ')})`).join('  \u00b7  ');
  el.innerHTML =
    `<div class="hrow">`
    + refRows
    + `<div class="etitle" style="margin-top:10px">Soil</div>`
    + `<div class="wbrow">${sq(soilP, 'Perceived', lSoilP)}${conn}${sq(lSoilO.map(srgbEnc), 'Measured', lSoilO)}</div>`
    + `</div>`
    + `<div class="hlab" style="margin-top:7px">targets: ${targets}</div>`;
}

// ---- full-resolution stage visuals ------------------------------------------
// These crop the WORKING ARRAY at full photo resolution (outputs/crops/, cut at
// build time from exactly the pixels the algorithm processes -- never the 600px
// display thumbnail). The ROI polygon is applied at display time as a clip-path,
// so only the pixels that move on to the next stage are ever shown.

const srgbLin = u => {
  const s = u / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
};
const srgbEnc = u => {
  const s = Math.max(0, u);
  return 255 * (s <= 0.0031308 ? s * 12.92 : 1.055 * Math.pow(s, 1 / 2.4) - 0.055);
};

function wbGains(rec, forceSingle) {
  // exact ports of run_eval.correct / correct_gain_pairs: gains live in LINEAR
  // light (the true sRGB transfer above, not a 2.2 shortcut -- displayed numbers
  // must match the harness bit-for-bit)
  const lin = srgbLin;
  let anchors = (REF_OPTS[refSel.value] || [])
    .map(t => rec.refs.find(x => x.type === t)).filter(Boolean)
    .map(rf => {
      const st = (rec.roistats || {})[rf.type] || {};
      const m = currentPipe() === 'production' ? st.prodResult : st.candResult;
      return { m: m, v: IDEALS[rf.type] };
    }).filter(a => a.m && a.v);
  if (forceSingle && anchors.length > 1) anchors = anchors.slice(0, 1);
  if (!anchors.length) return [1, 1, 1];
  return [0, 1, 2].map(c => {
    if (anchors.length === 1) {
      return Math.max(0, Math.min(2.2, lin(anchors[0].v[c]) / Math.max(1e-6, lin(anchors[0].m[c]))));
    }
    let num = 0, den = 0;
    anchors.forEach(a => { const m = lin(a.m[c]); num += m * lin(a.v[c]); den += m * m; });
    return Math.max(0, Math.min(2.2, num / Math.max(1e-9, den)));
  });
}

function wbFilterSvg(id, g) {
  const e = (1 / 2.2).toFixed(4);
  return `<svg width="0" height="0" style="position:absolute"><filter id="${id}" color-interpolation-filters="sRGB">` +
    `<feComponentTransfer><feFuncR type="gamma" exponent="2.2"/><feFuncG type="gamma" exponent="2.2"/><feFuncB type="gamma" exponent="2.2"/></feComponentTransfer>` +
    `<feComponentTransfer><feFuncR type="linear" slope="${g[0].toFixed(4)}"/><feFuncG type="linear" slope="${g[1].toFixed(4)}"/><feFuncB type="linear" slope="${g[2].toFixed(4)}"/></feComponentTransfer>` +
    `<feComponentTransfer><feFuncR type="gamma" exponent="${e}"/><feFuncG type="gamma" exponent="${e}"/><feFuncB type="gamma" exponent="${e}"/></feComponentTransfer>` +
    `</filter></svg>`;
}

function groupCropHtml(rec, group, mode, filtId, maxW, maxH) {
  const cr = CROPS[rec.filename];
  if (!cr || !cr.region) return '<div class="vhint">crops not built</div>';
  const bb = groupBBox(group.rois);
  const w = Math.max(1, bb.x1 - bb.x0), h = Math.max(1, bb.y1 - bb.y0);
  const boxW = maxW || 320, boxH = maxH || 190;
  // every patch presents at the SAME size: scale to fill the frame (no upscale
  // cap -- a small ROI is shown as what it is), then shrink slightly so the
  // contrasting plate reads as a margin ring around the pixels
  const s = Math.min(boxH / h, boxW / w) * 0.88;
  const dw = Math.round(w * s), dh = Math.round(h * s);
  const ox = Math.round((boxW - dw) / 2), oy = Math.round((boxH - dh) / 2);
  const imgs = group.rois.map((roi, ri) => {
    const key = (group.keys || [])[ri];
    const ent = cr.rois[key];
    if (!ent) return '';
    const x0 = ent[0], y0 = ent[1], cw = ent[2], ch = ent[3];
    const src = (mode === 'punch' && ent[5]) ? ent[5] : ent[4];
    const pts = roi.map(p =>
      `${((p.x - x0) / cw * 100).toFixed(3)}% ${((p.y - y0) / ch * 100).toFixed(3)}%`).join(',');
    const filt = (mode === 'wb' && filtId) ? `filter:url(#${filtId});` : '';
    return `<img src="crops/${src}" style="position:absolute;left:${(ox + (x0 - bb.x0) * s).toFixed(1)}px;`
      + `top:${(oy + (y0 - bb.y0) * s).toFixed(1)}px;width:${(cw * s).toFixed(1)}px;height:${(ch * s).toFixed(1)}px;`
      + `clip-path:polygon(${pts});${filt}">`;
  }).join('');
  return `<div class="ecrop eplate" style="width:${boxW}px;height:${boxH}px">${imgs}</div>`;
}

function applies(s) {
  const start = startSel.value;
  // Only the selected route's entry stages appear; the others are greyed in the
  // flowchart and omitted from the stage cards.
  if (s.id === 'A') return start === 'raw' || start === 'post';   // Take photo
  if (s.id === 'B') return start === 'raw'                        // RAW pipeline
                     && s.pipelines.indexOf(currentPipe()) >= 0;
  if (s.id === 'C') return start === 'post';                      // POST pipeline
  if (s.id === 'D') return start === 'file';                      // Select file
  return s.pipelines.indexOf(currentPipe()) >= 0;
}

function refresh() {
  syncStart();
  fillFiles();
  const rec = REGISTRY[fileSel.value];

  STAGES.forEach(s => {
    const el = document.getElementById('var-' + s.id);
    if (el) el.textContent = (VARIANTS[s.id] || {})[currentPipe()] || '';
  });
  fillSelect(refSel, rec.refOptions, 'no reference annotated');
  fillSelect(stateSel, rec.stateOptions, 'no soil annotated');
  drawCapture();
  drawB();
  drawE();
  drawF();
  drawG(); drawH(); drawI(); drawJ(); drawK(); drawL(); drawM(); drawN();
  drawChart();

  // flowchart greying runs AFTER drawChart, which re-creates the SVG nodes
  STAGES.forEach(s => {
    const on = applies(s);
    const card = document.getElementById('card-' + s.id);
    if (card) card.classList.toggle('off', !on);
    const el = document.getElementById('node-' + s.id);
    if (el) el.classList.toggle('off', !on);
  });

  // the same thumbnail at A-D: one photo, one decode, four places. The shown size is
  // COMPUTED from the 300px card cap rather than measured -- measuring a hidden card
  // (display:none) reports 0x0.
  const fit = Math.min(300 / Math.max(1, rec.w), 300 / Math.max(1, rec.h), 1);
  const shown = `${Math.round(rec.w * fit)}\u00d7${Math.round(rec.h * fit)}`;
  ['A', 'B', 'C', 'D'].forEach(function (idp) {
    const thumb = document.getElementById('thumb' + idp);
    if (!thumb) return;
    const info = document.getElementById('thumb' + idp + 'Info');
    if (info) info.textContent = rec.thumb
      ? `${rec.w}\u00d7${rec.h} source \u2192 ${shown} shown` : 'thumbnail unavailable';
    thumb.src = rec.thumb || '';
    thumb.title = rec.filename;
  });
}

// ---- flowchart (dagre for layout, our own SVG for content) ---------------
function drawChart() {
  const src = currentSource(), pipe = currentPipe();
  const g = new dagre.graphlib.Graph().setGraph({ rankdir: 'TB', nodesep: 26, ranksep: 54 })
    .setDefaultEdgeLabel(() => ({}));
  STAGES.forEach(s => {
    g.setNode(s.id, { width: 232, height: 66, label: `${s.letter}. ${s.name}`,
                      off: !applies(s), id: s.id });
  });
  // D sits at A's height: its edge into the working array spans two ranks so the two
  // entry points share the top row. Without this dagre's network-simplex pulls D down
  // to rank 1 to shorten that edge (minlen is the only per-edge rank say we have).
  EDGES.forEach(([a, b]) => g.setEdge(a, b, (a === 'D' && b === 'E') ? { minlen: 2 } : {}));
  dagre.layout(g);

  const pad = 24;
  const ns = g.nodes().map(n => g.node(n));
  const W = Math.max(...ns.map(n => n.x + n.width)) + pad * 2;
  const H = Math.max(...ns.map(n => n.y + n.height)) + pad * 2;
  const off = id => {
    const s = STAGES.find(x => x.id === id);
    return !applies(s);
  };

  let edges = '';
  g.edges().forEach(e => {
    const en = g.edge(e), isOff = off(e.v) || off(e.w);
    let pts = en.points.map(p => [p.x + pad, p.y + pad]);
    if (e.v === 'D' && e.w === 'E') {
      // custom route: D drops through the clear gap below the capture row, runs left
      // and enters the working array from the top. The old right-hand lane now holds
      // the ROIs box (F) and would read as D -> F.
      const dn = g.node('D'), wn = g.node('E'), cn = g.node('C');
      const yMid = (cn.y + cn.height / 2 + wn.y - wn.height / 2) / 2 + pad;
      pts = [[dn.x + pad, dn.y + dn.height / 2 + pad],
             [dn.x + pad, yMid],
             [wn.x + pad, yMid],
             [wn.x + pad, wn.y - wn.height / 2 + pad - 2]];
    }
    edges += `<polyline points="${pts.map(p => p.join(',')).join(' ')}" fill="none" stroke="${isOff ? '#d3d8d5' : '#5d7f6c'}" stroke-width="${isOff ? 1.5 : 2.2}" ${isOff ? 'stroke-dasharray="5,4"' : ''}/>`;
    const last = pts[pts.length - 1], prev = pts[pts.length - 2];
    if (prev) {
      const ang = Math.atan2(last[1] - prev[1], last[0] - prev[0]), L = 9;
      const p1 = [last[0], last[1]];
      const p2 = [p1[0] - L * Math.cos(ang - .42), p1[1] - L * Math.sin(ang - .42)];
      const p3 = [p1[0] - L * Math.cos(ang + .42), p1[1] - L * Math.sin(ang + .42)];
      edges += `<polygon points="${p1} ${p2} ${p3}" fill="${isOff ? '#d3d8d5' : '#5d7f6c'}"/>`;
    }
  });

  let nodes = '';
  STAGES.forEach(s => {
    const n = g.node(s.id);
    const x = n.x - n.width / 2 + pad, y = n.y - n.height / 2 + pad;
    nodes += `<g id="node-${s.id}">
      <rect x="${x}" y="${y}" width="${n.width}" height="${n.height}" rx="9"
            fill="${n.off ? '#f4f5f4' : '#fff'}" stroke="${n.off ? '#c9cfcb' : '#2c5c46'}"
            stroke-width="2" ${n.off ? 'stroke-dasharray="6,4"' : ''}/>
      <circle cx="${x + 22}" cy="${y + n.height / 2}" r="13" fill="${n.off ? '#c1c7c3' : '#173d2c'}"/>
      <text x="${x + 22}" y="${y + n.height / 2 + 5}" text-anchor="middle" fill="#fff"
            font-size="13" font-weight="700">${s.letter}</text>
      <text x="${x + 44}" y="${y + n.height / 2 - 2}" fill="${n.off ? '#9aa19c' : '#1a1a1a'}"
            font-size="13" font-weight="600">${s.name}</text>
      <text x="${x + 44}" y="${y + n.height / 2 + 15}" fill="${n.off ? '#b3b9b5' : '#6b736e'}"
            font-size="10">${(s.pipelines.length === 3 ? 'all pipelines' : s.pipelines.join(' · '))}</text>
    </g>`;
  });

  document.getElementById('chart').innerHTML =
    `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${edges}${nodes}</svg>`;
}

fileSel.onchange = refresh;
pipeSel.onchange = refresh;
refSel.onchange = refresh;
stateSel.onchange = refresh;
startSel.onchange = refresh;
refresh();
</script>
</body></html>
'''


def main():
    html, nfailed = build()
    out = os.path.join(OUT, 'pipeline.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'wrote pipeline.html ({os.path.getsize(out) // 1024} KB, '
          f'{len(STAGES)} stages, {len(EDGES)} edges)')
    if nfailed:
        print(f'WARNING: {nfailed} stage check(s) failed — the page will say so.')
        return 1
    print('all stages match run_eval.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())