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
Sync the soil-color photo library from the shared Google Drive folder and build
a manifest for the evaluation harness.

- Reads library.xlsx (spreadsheet) for ID -> wet/dry state, lighting, notes.
- Walks the public Drive folder tree (no auth needed for shared folders).
- Downloads each image whose filename contains a sample ID into photos/{ID}/.
- Ground-truth Munsell is parsed from the FILENAME; the wet/dry STATE comes from
  the spreadsheet's "State when color determined" column.
- Writes manifest.csv (incremental: only new IDs are fetched).

Usage:
  .venv/bin/python sync_photos.py            # sync + build manifest
  .venv/bin/python sync_photos.py --manifest  # rebuild manifest only (no download)
"""
import csv
import html
import io
import json
import os
import re
import sys
import urllib.request

import openpyxl

import parse_filename
from parse_filename import parse_filename as _pf
import solar_angle

HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(DATA, 'library.xlsx')
PHOTOS = os.path.join(ROOT, 'photos')
MANIFEST = os.path.join(DATA, 'manifest.csv')
FOLDER_ID = '1nSM5A6Yfq64SzPUL-ECUXvAFkUeQnuE2'  # shared "Color Test" folder

IMG_EXT = ('.heic', '.jpg', '.jpeg', '.png')
RAW_EXT = ('.dng',)  # RAW only fetched with --raw (needs rawpy to decode)
SKIP_DIR = ('not useful', 'not useful photos', 'not useful 2')

# filename -> ground-truth Munsell, e.g. 7.5YR4_2-010-...  or  4YR6/2-034-...
#   hue may have a decimal (7.5YR); value/chroma separated by _ or /
MUNSELL_RE = re.compile(
    r'^(\d+(?:\.\d+)?(?:R|YR|Y|GY|G|BG|B|PB|RP|P))'  # hue
    r'([\d.]+)[_/](\d+)'                              # value _ chroma
    r'-\s*(\d{3})',                                   # sample ID (3 digits)
    re.I,
)


def parse_name(name):
    """Return (munsell_string, sample_id) from a filename, or (None, None).
    Handles both the old (Munsell-prefixed) and new (ID-first) filename formats.
    NB: do NOT use os.path.basename here — Drive titles can contain '/' (e.g.
    '4YR6/2-034-...') and basename would truncate at it."""
    p = _pf(name)
    sid = p.get('id')
    if not sid:
        return None, None
    munsell = p.get('munsell')
    if munsell:
        m = re.match(r'^(\d+(?:\.\d+)?(?:R|YR|Y|GY|G|BG|B|PB|RP|P))([\d.]+)[_/](\d+)$', munsell)
        if m:
            munsell = f'{m.group(1)} {m.group(2)}/{m.group(3)}'
    return munsell, sid


def safe_name(name):
    """Drive title -> filesystem-safe filename (strip path separators)."""
    return name.replace('/', '_').replace('\\', '_')


GOOGLE_SHEET_ID = '1ZPWkFrfZXwJEfxddM2SUPlkckDcdFlTB3LLVNSjiJ6g'
PHOTOS_GID = '1231510876'   # Photos tab (per-photo source of truth)
SAMPLES_GID = '0'           # Samples tab (provenance)


def _fetch_sheet_csv(gid):
    """Fetch one tab of the live Google Sheet as CSV rows (source of truth)."""
    url = f'https://docs.google.com/spreadsheets/d/{GOOGLE_SHEET_ID}/export?format=csv&gid={gid}'
    txt = urllib.request.urlopen(url, timeout=30).read().decode('utf-8')
    return list(csv.reader(io.StringIO(txt)))


def _row_index(rd):
    hdr = rd[0]
    idx = {h: i for i, h in enumerate(hdr) if h}

    def g(row, k):
        i = idx.get(k)
        return (row[i] or '').strip() if i is not None and i < len(row) else ''
    return g


def read_photos_sheet():
    """filename -> per-photo metadata from the LIVE Photos tab (authoritative).
    Encodes the restructured columns: dual Munsell (Dry/Wet), Lighting (Direct/Shade),
    Weather, Inside/Outside, and the per-photo angle."""
    rd = _fetch_sheet_csv(PHOTOS_GID)
    g = _row_index(rd)
    out = {}
    for row in rd[1:]:
        fn = g(row, 'filename')
        if not fn:
            continue
        out[fn] = {
            'id': g(row, 'Sample ID'),
            # Book (human) Munsell truth -> kept in munsell_dry/munsell_wet for back-compat.
            'munsell_dry': g(row, 'Munsell Book - Dry'),
            'munsell_wet': g(row, 'Munsell Book - Wet'),
            # Spectrometer (objective) truth -> stored alongside; 'Specro - Dry' is a typo in the Sheet.
            'munsell_spectro_dry': g(row, 'Spectro - Dry') or g(row, 'Specro - Dry'),
            'munsell_spectro_wet': g(row, 'Spectro - Wet'),
            'wet_present': g(row, 'Wet soil present'),
            'dry_present': g(row, 'Dry soil present'),
            'io': g(row, 'Inside/Outside'),
            'weather': g(row, 'Weather'),
            'lighting': g(row, 'Lighting'),          # Direct / Shade
            'source': g(row, 'RAW/POST'),
            'os': g(row, 'OS'),
            'device': (g(row, 'Make') + ' ' + g(row, 'cameraModel')).strip(),
            'angle': g(row, 'Angle of sun'),
            'timestamp': g(row, 'DateTimeOriginal') or g(row, 'DateTime'),
            'coords': g(row, 'Photo coordinates'),
        }
    return out


def read_samples_sheet():
    """sample id -> provenance/notes from the LIVE Samples tab."""
    rd = _fetch_sheet_csv(SAMPLES_GID)
    g = _row_index(rd)
    out = {}
    for row in rd[1:]:
        sid = g(row, 'ID')
        if not sid:
            continue
        out[sid] = {
            'notes': g(row, 'Notes'),
            'provenance': g(row, 'Provenance'),
            'who': g(row, 'Who classified'),
        }
    return out


def read_spreadsheet():
    """Back-compat: ID -> merged per-sample view (Samples tab)."""
    return read_samples_sheet()


def list_folder(fid):
    """Public Drive folder -> [(file_id, name)] for direct children."""
    url = f'https://drive.google.com/embeddedfolderview?id={fid}#list'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    page = urllib.request.urlopen(req, timeout=30).read().decode('utf-8', 'replace')
    entries = re.findall(
        r'flip-entry" id="entry-([A-Za-z0-9_-]+)"(.*?)flip-entry-title">([^<]*)', page, re.S)
    return [(eid, html.unescape(name.strip())) for eid, _, name in entries]


def is_image(name, exts):
    return name.lower().endswith(exts)


def is_folder(name, exts):
    # folders have no image extension in this listing
    return not is_image(name, exts)


def walk(device, fid, out, exts):
    """Collect (device, file_id, name) for every image under fid."""
    for eid, name in list_folder(fid):
        if any(s in name.lower() for s in SKIP_DIR):
            continue
        if is_folder(name, exts):
            walk(device, eid, out, exts)
        elif is_image(name, exts):
            out.append((device, eid, name))


def download(file_id, dest):
    """Fetch a Drive file to dest, preserving the original format/bytes.
    The eval reads these originals so color extraction is not degraded by
    re-encoding. Returns dest."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest  # already have it
    url = f'https://drive.google.com/uc?export=download&id={file_id}'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as f:
        f.write(r.read())
    return dest


def display_copy(orig_path):
    """Return a browser-renderable path for the annotation canvas. Chromium
    can't decode HEIC or DNG, so those get a same-size JPEG copy (display
    only — the eval still reads the original). JPG/PNG are already fine.
    DNG copies use run_eval.decode_raw_srgb so the canvas matches the raw
    measurement array exactly (ROI coords are absolute pixels in this space)."""
    ext = orig_path.lower().rsplit('.', 1)[-1]
    if ext in ('jpg', 'jpeg', 'png'):
        return orig_path
    if ext in ('heic', 'heif'):
        jpg = os.path.splitext(orig_path)[0] + '__disp.jpg'
        if not os.path.exists(jpg):
            from PIL import Image
            import pillow_heif
            pillow_heif.register_heif_opener()
            im = Image.open(orig_path).convert('RGB')
            im.save(jpg, 'JPEG', quality=92)
        return jpg
    if ext in ('dng',):
        jpg = os.path.splitext(orig_path)[0] + '__disp.jpg'
        if not os.path.exists(jpg):
            from PIL import Image
            from run_eval import decode_raw_srgb
            arr = decode_raw_srgb(orig_path)
            if arr is None:
                return orig_path
            Image.fromarray(arr).save(jpg, 'JPEG', quality=92)
        return jpg
    return orig_path


def main():
    only_manifest = '--manifest' in sys.argv
    # Always include RAW/DNG so the deliberate RAW captures are part of the
    # manifest and the eval. Previously RAW_EXT was gated behind a --raw flag,
    # which silently dropped every DNG and undercounted the RAW track.
    # '--no-raw' opts out if a POST-only manifest is ever wanted.
    exts = IMG_EXT if '--no-raw' in sys.argv else IMG_EXT + RAW_EXT
    photos = read_photos_sheet()      # filename -> per-photo metadata (source of truth)
    samples = read_samples_sheet()    # id -> provenance
    print(f'live sheet: {len(photos)} photos, {len(samples)} samples')
    # filename -> solar elevation (deg) from the sheet's "Angle of sun"; EXIF fallback
    try:
        sun = json.load(open(os.path.join(DATA, 'sun_angles.json')))
    except Exception:
        sun = {}
    # preserve any existing needs_review flags across re-syncs (keyed by filename)
    old_review = {}
    if os.path.exists(MANIFEST):
        for _r in csv.DictReader(open(MANIFEST)):
            old_review[_r['filename']] = _r.get('needs_review', '')

    images = []
    print('listing Drive folder tree...')
    for eid, name in list_folder(FOLDER_ID):
        if not is_folder(name, exts) or any(s in name.lower() for s in SKIP_DIR):
            continue
        walk(name, eid, images, exts)
    print(f'found {len(images)} images across device folders')

    # group images by sample ID, keep every device folder
    by_id = {}
    for device, fid, name in images:
        munsell, sid = parse_name(name)
        if not sid:
            continue
        by_id.setdefault(sid, []).append({'device': device, 'file_id': fid, 'name': name, 'munsell': munsell})

    os.makedirs(PHOTOS, exist_ok=True)
    rows = []
    for sid in sorted(by_id):
        entries = by_id[sid]
        for e in entries:
            dest_dir = os.path.join(PHOTOS, sid)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, f"{safe_name(e['device'])}__{safe_name(e['name'])}")
            disp = ''
            if not only_manifest:
                try:
                    download(e['file_id'], dest)
                    print(f'  [{sid}] {e["device"]} / {e["name"]}')
                except Exception as ex:
                    print(f'  [{sid}] FAILED {e["name"]}: {ex}')
                    dest = ''
            if dest and os.path.exists(dest):
                try:
                    disp = display_copy(dest)
                except Exception:
                    disp = dest
            pm = photos.get(e['name'], {})
            sm = samples.get(sid, {})
            mdry, mwet = pm.get('munsell_dry', ''), pm.get('munsell_wet', '')
            sdry, swet = pm.get('munsell_spectro_dry', ''), pm.get('munsell_spectro_wet', '')
            wet_p = (pm.get('wet_present', '') or '').upper() == 'TRUE' or 'wet' in e['name']
            dry_p = (pm.get('dry_present', '') or '').upper() == 'TRUE' or 'dry' in e['name']
            # backward-compat single state/truth (dual-munsell handled downstream)
            if mwet and wet_p:
                state_v, truth_v = 'Wet', mwet
            elif mdry and dry_p:
                state_v, truth_v = 'Dry', mdry
            else:
                state_v, truth_v = '', (mdry or mwet or e['munsell'] or '')
            rows.append({
                'id': sid,
                'state': state_v,
                'ground_truth_munsell': truth_v,
                'munsell_dry': mdry,
                'munsell_wet': mwet,
                'munsell_spectro_dry': sdry,
                'munsell_spectro_wet': swet,
                'wet_present': 'TRUE' if wet_p else '',
                'dry_present': 'TRUE' if dry_p else '',
                'weather': pm.get('weather', ''),
                'lighting': pm.get('lighting', ''),   # Direct / Shade (the new factor)
                'io': pm.get('io', ''),
                'source': pm.get('source', ''),
                'os': pm.get('os', ''),
                'device': (solar_angle.exif_device(dest) if dest and os.path.exists(dest) else '') or pm.get('device') or e['device'],
                'timestamp': pm.get('timestamp', ''),
                'notes': sm.get('notes', ''),
                'provenance': sm.get('provenance', ''),
                'filename': e['name'],
                'drive_file_id': e['file_id'],
                'local_path': os.path.relpath(dest, ROOT) if dest else '',
                'display_path': os.path.relpath(disp, ROOT) if disp else '',
                'angle': pm.get('angle') or sun.get(e['name']) or (solar_angle.file_angle(dest) if dest and os.path.exists(dest) else None) or '',
                'needs_review': old_review.get(e['name'], ''),
            })

    with open(MANIFEST, 'w', newline='') as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f'\nwrote {MANIFEST} ({len(rows)} rows, {len(by_id)} sample IDs)')


if __name__ == '__main__':
    main()
