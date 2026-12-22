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
Generate annotate.html from annotate.template.html + manifest.csv.

Reads the template (HTML/CSS/JS with a __PHOTOS__ placeholder) and injects the
photo list so the page works from file:// (no server). Photos load via the
browser-renderable display copies (see display_path); the eval reads the
originals (local_path).

Usage: .venv/bin/python generate_annotate.py
"""
import csv
import json
import os
import sys
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from parse_filename import parse_filename  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(DATA, 'manifest.csv')
TEMPLATE = os.path.join(HERE, 'annotate.template.html')
# Written to the project root so the photo paths ("photos/…") resolve — the tool must
# sit where photos/ is a subfolder, or the canvas can't load images (and then draw()
# bails before painting the ROIs).
OUT = os.path.join(ROOT, 'annotate.html')


def load_photos():
    rows = list(csv.DictReader(open(MANIFEST)))
    try:
        ann = json.load(open(os.path.join(DATA, 'annotations.json')))
    except Exception:
        ann = {}
    photos = []
    for r in rows:
        if not r.get('local_path'):
            continue
        rois = ann.get(r['filename'], {}).get('rois', {})
        fn_meta = parse_filename(r['filename'])
        # Lighting tags default from the FILENAME (the tagging spec calls it
        # authoritative). Contradictory (e.g. both Direct and Shade) or missing
        # -> blank; we never guess which one the shooter meant.
        _lt = fn_meta.get('light_types') or []
        _single_light = _lt[0] if len(_lt) == 1 else ''
        photos.append({
            'id': r['id'],
            'state': r['state'],
            'gt': r['ground_truth_munsell'],
            'weather': fn_meta.get('weather') or '',
            'lighting': _single_light,
            'device': r['device'],
            'format': r.get('source', ''),
            'filename': r['filename'],
            'timestamp': r.get('timestamp', ''),
            'hasRois': bool(rois),
            'needsReview': r.get('needs_review') == 'TRUE',
            # multi-sample support: sample IDs parsed from the filename (drives the
            # soil-ROI sample dropdown); a single sample is pre-selected by default.
            'samples': fn_meta.get('samples') or [],
            'dryPresent': bool(fn_meta.get('dry_present')),
            'wetPresent': bool(fn_meta.get('wet_present')),
            'lightTypes': fn_meta.get('light_types') or [],
            # browser view (JPEG display copy); run_eval reads local_path (original)
            'path': r.get('display_path') or r['local_path'],
        })
    # sort by device, then format (RAW/POST), then timestamp
    photos.sort(key=lambda p: (str(p.get('device') or ''), str(p.get('format') or ''), str(p.get('timestamp') or '')))
    return photos


def main():
    photos = load_photos()
    roi_types = json.load(open(os.path.join(DATA, 'roi_types.json')))
    mrows = list(csv.DictReader(open(MANIFEST)))
    mcols = list(mrows[0].keys()) if mrows else []
    tmpl = open(TEMPLATE).read()
    try:
        ann_embed = json.load(open(os.path.join(DATA, 'annotations.json')))
    except Exception:
        ann_embed = {}
    html = (tmpl.replace('__PHOTOS__', json.dumps(photos))
            .replace('__ROI_TYPES__', json.dumps(roi_types))
            .replace('__ANNOTATIONS__', json.dumps(ann_embed))
            .replace('__MANIFEST__', json.dumps({'cols': mcols, 'rows': mrows})))
    with open(OUT, 'w') as f:
        f.write(html)
    print(f'wrote {OUT} ({len(photos)} photos, {len(roi_types)} ROI types embedded, {os.path.getsize(OUT)//1024} KB)')


if __name__ == '__main__':
    main()