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
"""Run the three pipelines against the Multi-Ref Munsell CHART dataset.

This is deliberately a SEPARATE test from the soil evaluation. It writes its own
results file and its own report; nothing here feeds the soil numbers.

Why it is worth running at all: it is the one genuinely held-out set we have.
  * captured Aug 2026, before any of our pipeline decisions
  * Pixel 4 / Pixel 7 / iPhone 16 Pro Max -- none of which are in the soil library
    (iPhone 12 + OnePlus), so it tests the device generalisation we cannot test
    on our own photos
  * 13 Munsell hues instead of the single 7.5YR
  * nominal truth per chip, with no human book-reading in the loop

Important differences from the soil run, stated so the numbers are not misread:
  * the targets are printed CHIPS, not soil. They are flatter and more uniform than
    a soil patch, so the absolute dE00 will not match the soil figures. The
    RANKING of the three pipelines is what transfers.
  * candidate plus applies the FROZEN soil bias model (outputs/bias_model.json),
    never refitted here. Applying a model trained on soil + two phones to printed
    chips on three new phones is exactly the out-of-domain test we cannot do on the
    soil library.
  * each chip has a punch hole, so pixels are sampled from around it, never inside.

Usage: .venv/bin/python pipeline/run_munsell_ref.py
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from PIL import Image, ImageDraw, ImageOps  # noqa: E402
import pillow_heif  # noqa: E402
pillow_heif.register_heif_opener()

from run_eval import (  # noqa: E402
    reduce_production, reduce_candidate, correct, correct_gain_pairs,
    rgb_to_lab, munsell_to_lab, deltaE00, _bias_feat, load_soil_colors, palette_lab,
    nearest_valid,
)

ANN = os.path.join(ROOT, 'munsell_ref', 'annotations.json')
PHOTOS = os.path.join(ROOT, 'munsell_ref', 'photos')
OUT_CSV = os.path.join(OUT, 'munsell_ref_results.csv')
BIAS = os.path.join(OUT, 'bias_model.json')

# our card names -> the reference labels the soil bias model was fitted on
BIAS_REF = {
    'WhiBal (Gray)': 'WhiBal Card',
    '18% Gray': 'Grey Card',
    'Printer paper': 'Printer paper',
    'Yellow Postit': 'Postit',          # Postit is the base level of the one-hot
}
CARD_IDEAL = {
    'WhiBal (Gray)': [182, 182, 182],
    'WhiBal (White)': [240, 240, 240],
    '18% Gray': [118, 118, 118],
    'Printer paper': [241, 241, 241],
    'Yellow Postit': [250, 242, 161],
}


def measure_chip(img, pts):
    """Pixels of a chip ROI, excluding its punch hole. Returns a pixel CLOUD.

    The soil extractor drops near-white pixels as blown highlights -- correct for
    soil, wrong here, where the lightest chips (8/1) ARE near-white. So we mask the
    polygon and drop the central disc instead, which is where the hole is.

    This must return the cloud, not a summary colour: reduce_production and
    reduce_candidate are reductions OVER a pixel distribution (median-cut dominant
    colour, drop-the-darkest). Feeding one pre-averaged colour makes them degenerate
    -- measured here: median-cut on a single colour returns pure black, so production
    predicted black for every chip and its dE00 carried no per-photo information at
    all. See measure_card for the single-colour case."""
    H, W = img.shape[:2]
    mask = Image.new('L', (W, H), 0)
    ImageDraw.Draw(mask).polygon([(p['x'], p['y']) for p in pts], fill=255)
    m = np.asarray(mask) > 0
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    cy, cx = float(ys.mean()), float(xs.mean())
    rad = 0.45 * float(min(xs.max() - xs.min(), ys.max() - ys.min()))
    yy, xx = np.mgrid[0:H, 0:W]
    keep = m & (np.hypot(xx - cx, yy - cy) > rad)
    if keep.sum() < 40:
        keep = m
    return img[keep].astype(float)


def measure_card(img, pts):
    """Median colour of a reference-card ROI -> a single RGB triple.

    The white-balance step wants one colour per card, so this one IS a summary."""
    px = measure_chip(img, pts)
    if px is None or len(px) == 0:
        return None
    return np.median(px, axis=0)


def main():
    bias = json.load(open(BIAS))
    W = np.asarray(bias['W'], float)
    ref_cond = list(bias['REF_COND'])
    ann = json.load(open(ANN))
    files = {}
    for root, _, names in os.walk(PHOTOS):
        for n in names:
            files[n] = os.path.join(root, n)

    rows = []
    for fn, e in sorted(ann.items()):
        path = files.get(fn)
        if not path:
            continue
        # the ROIs are written in the exif-transposed frame; sample the same one
        img = np.asarray(ImageOps.exif_transpose(Image.open(path).convert('RGB')))
        rois = e['rois']
        cards = {}
        for name, ideal in CARD_IDEAL.items():
            r = rois.get(name)
            if r:
                px = measure_card(img, r['pts'])
                if px is not None:
                    cards[name] = px
        if not cards:
            continue
        for key, roi in rois.items():
            if not roi.get('value'):
                continue
            px = measure_chip(img, roi['pts'])
            if px is None or len(px) == 0:
                continue
            truth_spec = roi.get('expected') or ''
            try:
                tlab = np.asarray(munsell_to_lab(truth_spec), float)
            except Exception:
                continue
            for card_name, card_px in cards.items():
                ideal = CARD_IDEAL[card_name]
                arms = {
                    'production': (reduce_production(px), 'modal'),
                    'candidate': (reduce_candidate(px), 'dropdarkest'),
                }
                for pipe, (reduced, _mode) in arms.items():
                    corr = correct(reduced, card_px, ideal)
                    lab = rgb_to_lab(corr)
                    rows.append((fn, e.get('page', ''), e.get('device', ''), truth_spec,
                                 roi.get('hue', ''), roi.get('value'), roi.get('chroma'),
                                 card_name, pipe, round(float(deltaE00(lab, tlab)), 3)))
                # candidate plus = candidate reduction + multi-patch WB + the FROZEN
                # soil bias model, applied out of domain on purpose
                reduced = reduce_candidate(px)
                extra = cards.get('WhiBal (White)')
                if card_name == 'WhiBal (Gray)' and extra is not None:
                    corr = correct_gain_pairs(reduced, [(card_px, ideal),
                                                        (extra, CARD_IDEAL['WhiBal (White)'])])
                else:
                    corr = correct(reduced, card_px, ideal)
                lab = rgb_to_lab(corr)
                ref_lbl = BIAS_REF.get(card_name, 'Postit')
                lab_b = np.asarray(_bias_feat(lab, 'Dry', 'post', ref_lbl) @ W, float)
                rows.append((fn, e.get('page', ''), e.get('device', ''), truth_spec,
                             roi.get('hue', ''), roi.get('value'), roi.get('chroma'),
                             card_name, 'candidate plus', round(float(deltaE00(lab_b, tlab)), 3)))

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['filename', 'page', 'device', 'truth_munsell', 'hue', 'value', 'chroma',
                    'ref', 'pipeline', 'dE00'])
        w.writerows(rows)
    print(f'wrote {OUT_CSV}  ({len(rows)} measurements)')

    # summary: keep this separate from the soil numbers on purpose
    print(f'\n{"pipeline":18}{"n":>7}{"mean":>8}{"median":>8}{"p90":>8}')
    for pipe in ('production', 'candidate', 'candidate plus'):
        v = np.array([r[9] for r in rows if r[8] == pipe])
        if len(v):
            print(f'  {pipe:18}{len(v):7}{v.mean():8.2f}{np.median(v):8.2f}{np.percentile(v,90):8.2f}')
    print(f'\n{"reference card":18}{"n":>7}{"production":>12}{"candidate":>12}{"cand plus":>12}')
    for card in CARD_IDEAL:
        line = f'  {card:18}'
        n = 0
        for pipe in ('production', 'candidate', 'candidate plus'):
            v = [r[9] for r in rows if r[7] == card and r[8] == pipe]
            n = max(n, len(v))
            line += f'{(np.mean(v) if v else float("nan")):12.2f}'
        if n:
            print(line + f'{n:7}' if False else line)
    print(f'\n{"hue":18}{"n":>7}{"cand plus":>12}')
    hues = sorted({r[4] for r in rows if r[4]})
    for h in hues:
        v = [r[9] for r in rows if r[4] == h and r[8] == 'candidate plus']
        if v:
            print(f'  {h:18}{len(v):7}{np.mean(v):12.2f}')


if __name__ == '__main__':
    main()