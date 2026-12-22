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
"""Auto-tag WhiBal ROIs in data/annotations.json using tools/whibal_extract.py.

For every manifest photo with a local_path, runs the WhiBal detector on the ORIGINAL
image and writes card_quad + white/black/grey patch quads as reference ROIs. Preserves
soil + other reference ROIs. Only photos where the detector accepts are updated;
undetected photos keep their existing annotations. A backup is written first.

`tag_photos()` is the reusable entry point — the CLI below and the annotation tool's
background worker (`tools/autotag_watch.py`) both call it.

Usage:
  .venv/bin/python tools/update_whibal_annotations.py [--only FILENAME[,FILENAME..]] [--fill-only]
"""
import os
import csv
import json
import shutil
import sys
import time

sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from parse_filename import parse_filename  # noqa: E402
from whibal_opencv import OpenCVWhiBalDetector, load_template_pack  # noqa: E402
from whibal_extract import extract_card  # noqa: E402
from run_eval import decode_raw_srgb  # noqa: E402
from PIL import Image  # noqa: E402
import numpy as np  # noqa: E402

ANN = os.path.join(DATA, 'annotations.json')
MAN = os.path.join(DATA, 'manifest.csv')
TEMPLATE_PACK = ROOT / 'outputs' / 'whibal_baseline' / 'templates.npz'
KNOWN_PROCS = ('whibal', 'munsell')
LIGHT_FROM_FN = {'Direct': 'Direct', 'Shade': 'Shade', 'Mixed': None}

# the four ROIs this detector owns — and the only ones it is ever allowed to clear
WHIBAL_KEYS = ('WhiBal (Full)', 'WhiBal (Gray)', 'WhiBal (Black)', 'WhiBal (White)')


def to_dict_pts(quad):
    """Detector quads are [[x, y], ...]; annotation tool + scorer expect {x, y}.
    Normalize so WhiBal ROIs render correctly on canvas."""
    return [{'x': float(p[0]), 'y': float(p[1])} for p in quad]


def load_img(path):
    if path.lower().endswith('.dng'):
        return decode_raw_srgb(path)
    return np.asarray(Image.open(path).convert('RGB'))



# ROIs each detector owns. "Clear existing tags JUST for the selected processes"
# means removing exactly these and nothing else -- the Munsell SHEET outline is
# human-drawn and must survive, as must every other card and all soil ROIs.
WHIBAL_ROIS = ('WhiBal (Full)', 'WhiBal (Gray)', 'WhiBal (Black)', 'WhiBal (White)')


def is_whibal_roi(name, roi):
    return (name in WHIBAL_ROIS) or name.startswith('WhiBal (') or (isinstance(roi, dict) and roi.get('type', '').startswith('WhiBal'))


def is_munsell_chip_roi(name, roi):
    """Chip ROIs only -- the whole-sheet outline has no value/chroma and is kept."""
    return bool(isinstance(roi, dict) and (roi.get('value') or roi.get('chroma')))


def _merge_rois(touched, removed=None):
    """Merge {filename: {roi_name: roi}} (and deletions) into annotations.json as it
    stands on disk right now.

    Merging rather than flushing our in-memory copy is deliberate: these runs take
    minutes, during which the review tool can be writing hand-corrected ROIs. A
    wholesale write silently erased those edits once."""
    if not touched and not removed:
        return
    cur = json.load(open(ANN))
    for fn, adds in (touched or {}).items():
        cur.setdefault(fn, {}).setdefault('rois', {}).update(adds)
    for fn, names in (removed or {}).items():
        rois = cur.get(fn, {}).get('rois') or {}
        for n in names:
            rois.pop(n, None)
    json.dump(cur, open(ANN, 'w'), indent=2)


def _flag_review(man_patch):
    """needs_review=TRUE for photos that got new autotags, merged into the manifest
    as it stands now (same reasoning as _merge_rois)."""
    if not man_patch:
        return
    cur_rows = list(csv.DictReader(open(MAN)))
    by_fn = {r['filename']: r for r in cur_rows}
    for fn, patch in man_patch.items():
        row = by_fn.get(fn)
        if row is not None:
            row.update(patch)
    with open(MAN, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cur_rows[0].keys()))
        w.writeheader(); w.writerows(cur_rows)


def tag_photos(only=None, override=True, procs=('whibal',), on_progress=None,
               log=print, backup=True):
    """Run the selected auto-tagger(s) over manifest photos, in place on annotations.json.

    only      : iterable of filenames to restrict to (None = every photo with a file)
    override  : True  -> clear each selected process's own ROIs and redetect
                False -> non-destructive; only add ROIs that are missing
    procs     : which detectors to run: 'whibal' (reference cards), 'munsell' (chips)
    on_progress: fn(done, total, filename) called after each photo
    Returns a summary dict. Never raises on a per-photo failure — that photo is skipped.
    """
    procs = tuple(procs or ())
    unknown = [p for p in procs if p not in KNOWN_PROCS]
    if not procs or unknown:
        return {'error': f'unknown procs {unknown or list(procs)!r}; known: {list(KNOWN_PROCS)}',
                'updated': [], 'total': 0, 'seen': 0, 'skipped': 0}
    if 'whibal' in procs and not os.path.exists(TEMPLATE_PACK):
        return {'error': f'missing template pack: {TEMPLATE_PACK}',
                'updated': [], 'total': 0, 'seen': 0, 'skipped': 0}

    only_set = set(only) if only else None
    man = {r['filename']: r for r in csv.DictReader(open(MAN))}
    todo = [(fn, m) for fn, m in man.items()
            if (only_set is None or fn in only_set) and m.get('local_path')
            and os.path.exists(os.path.join(ROOT, m['local_path']))]
    total = len(todo)
    seen = skipped = 0
    updated = []

    backups = backup_data('autotag') if backup else {}
    if 'whibal' in procs:
        ann = json.load(open(ANN))
        templates = load_template_pack(TEMPLATE_PACK)
        by_name = {t.name: t for t in templates}
        detector = OpenCVWhiBalDetector(templates)
        touched = {}                    # filename -> {roi_name: roi}: only what WE wrote
        removed = {}                    # filename -> [roi_name]: only when overriding
        man_patch = {}                  # filename -> manifest fields (the review flag)

        for i, (filename, m) in enumerate(todo, 1):
            full = os.path.join(ROOT, m['local_path'])
            try:
                img = load_img(full)
                detection = detector.detect(img)
                if not detection.accepted:
                    skipped += 1
                    if on_progress:
                        on_progress(i, total, filename)
                    continue
                ref = extract_card(img, by_name[detection.template], detection).to_dict()
            except Exception as exc:                            # never let one photo kill the run
                skipped += 1
                log(f'  ! {filename}: {type(exc).__name__}: {exc}')
                if on_progress:
                    on_progress(i, total, filename)
                continue

            entry = ann.setdefault(filename, {'rois': {}})
            rois = entry['rois']
            fn_light = LIGHT_FROM_FN.get(parse_filename(filename).get('light_type'))
            # keep the human's light choice across a re-detect, so capture it BEFORE
            # any clearing below
            prev_light = {n: (v.get('light') if isinstance(v, dict) else None)
                          for n, v in rois.items()}

            if override:
                # "clear existing tags JUST for the processes that are selected":
                # drop only WhiBal ROIs, leave the Munsell sheet outline, the chips
                # and every soil ROI exactly as they are.
                drop = [n for n, v in rois.items() if is_whibal_roi(n, v)]
                if drop:
                    removed[filename] = drop
                    for n in drop:
                        rois.pop(n, None)

            def light_for(name):
                if prev_light.get(name) is not None:
                    return prev_light[name]
                cur = rois.get(name)
                return cur.get('light') if isinstance(cur, dict) and 'light' in cur else fn_light

            def put(name, quad):
                if not override and isinstance(rois.get(name), dict):
                    return False                                 # fill-only: keep what is there
                rois[name] = {'role': 'ref', 'light': light_for(name), 'pts': to_dict_pts(quad)}
                touched.setdefault(filename, {})[name] = rois[name]
                return True

            wrote = put('WhiBal (Full)', ref['card_quad'])
            for name, key in (('WhiBal (Gray)', 'gray'), ('WhiBal (Black)', 'black'), ('WhiBal (White)', 'white')):
                patch = ref['patches'].get(key)
                if patch is not None:
                    wrote = put(name, patch['quad']) or wrote
            if wrote:
                updated.append(filename)
                # anything a machine placed goes up for review
                man_patch[filename] = {'needs_review': 'TRUE'}
            seen += 1
            if on_progress:
                on_progress(i, total, filename)

        # MERGE just these ROIs into whatever is on disk now, once at the end. Never
        # flush `ann`: it was read at the start and the run takes minutes, during
        # which the review tool can be writing hand-corrected ROIs (that was lost
        # once). Only the ROIs we placed (or deliberately cleared) are touched.
        _merge_rois(touched, removed)
        _flag_review(man_patch)

    # ---- Munsell chips ----
    if 'munsell' in procs:
        from munsell_autotag import apply_tags as munsell_apply
        res = munsell_apply([fn for fn, _ in todo], override=override, log=log,
                            backup=False)          # already backed up above
        if res.get('error'):
            return {'error': res['error'], 'updated': updated, 'total': total,
                    'seen': seen, 'skipped': skipped, 'backups': backups}
        for fn, _meta, _n in res.get('updated') or []:
            if fn not in updated:
                updated.append(fn)
            seen += 1
        skipped += len(res.get('skipped') or [])

    return {'seen': seen, 'total': total, 'updated': updated, 'skipped': skipped,
            'override': override, 'procs': list(procs), 'backups': backups}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    if '--only' in argv:
        i = argv.index('--only')
        only = [s for s in argv[i + 1].split(',') if s]
    override = '--fill-only' not in argv
    res = tag_photos(only=only, override=override)
    if res.get('error'):
        print(f'error: {res["error"]}')
        return 1
    mode = 'override' if override else 'fill-only'
    print(f'WhiBal ROIs updated for {len(res["updated"])}/{res["seen"]} photos '
          f'({mode}; {res["skipped"]} skipped). Backup at {res["backup"]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
