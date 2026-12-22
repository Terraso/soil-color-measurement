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
"""Parse Soil Color photo filenames per the tagging spec.

Filename template (tags may appear in ANY order, hyphen-delimited):
    [Munsell]-[SampleID]-[Moisture]-[Processing]-[OS]-[Weather/Lighting]-[References].[ext]

Authoritative rules (from the "Tagging rules" sheet / Google Sheet):
  - Munsell:      [Hue][Value]/[Chroma]   e.g. 10YR5/2, 7.5YR4/3, 5YR2.5/1
  - Sample ID:    3-digit (001-999)
  - Moisture:     'dry' -> Dry soil present; 'wet' -> Wet soil present;
                  'dry-wet' -> both; absent -> neither flagged (blank)
  - Processing:   POST | RAW | WhatsApp
  - OS/Device:    Android | iOS | WhatsApp
  - Lighting:     Sunny | Cloudy | Inside | Outside   (the PHOTO's condition)
  - Light type:   direct | shade   (optional qualifier: was the soil lit by direct
                  sun or by open shade / diffuse light? Disambiguates "Sunny".)
  - References:   ref + letters {G,Y,S,W,P,M7.5YR}:
                    G = 18% Grey card      Y = Yellow Post-it
                    S = SpyderCheckr 24    W = WhiBal card
                    P = Standard printer paper   M7.5YR = Munsell 7.5YR swatch
  - Sub-shot:     -[a-z] optional sequence suffix (e.g. refG-a)
"""
import re

MUNSELL_RE = re.compile(r'^\d+(?:\.\d+)?YR[\d.]+/[\d.]+$')
ID_RE = re.compile(r'^\d{3}$')
SUBSHOT_RE = re.compile(r'^[a-z]$')
MSWATCH_RE = re.compile(r'M[\d.]+YR')          # e.g. M7.5YR inside a ref code

CARDS = {'G': '18% Gray', 'Y': 'Yellow Postit', 'S': 'SpyderChecker',
         'W': 'WhiBal', 'P': 'Printer paper'}
CARD_ORDER = ['18% Gray', 'Yellow Postit', 'SpyderChecker', 'WhiBal', 'Printer paper', 'Munsell 7.5 YR']


def parse_filename(fn):
    stem = fn.rsplit('.', 1)[0]
    ext = fn.rsplit('.', 1)[1].lower() if '.' in fn else ''
    tokens = stem.split('-')

    out = {
        'filename': fn, 'ext': ext, 'munsell': None, 'id': None,
        'samples': [], 'source': None, 'device': None, 'lighting': None, 'light_type': None,
        'weather': None, 'io': None,
        'dry_present': False, 'wet_present': False,
        'cards': set(), 'subshot': None, 'tokens': tokens,
    }
    _ltypes = set()
    _weathers = set()
    _ios = set()
    for t in tokens:
        if not t:
            continue
        tl = t.lower()
        if MUNSELL_RE.match(t):
            out['munsell'] = t
        elif ID_RE.match(t):
            out['samples'].append(t)
        elif tl in ('post', 'raw'):
            out['source'] = t.upper()
        elif tl == 'whatsapp':
            out['source'] = out['source'] or 'WhatsApp'
            out['device'] = out['device'] or 'WhatsApp'
        elif tl in ('android', 'ios'):
            out['device'] = t
        elif tl in ('sunny', 'cloudy'):          # Weather
            _weathers.add(t.capitalize())
        elif tl in ('inside', 'outside'):         # Inside/Outside
            _ios.add(t.capitalize())
        elif tl == 'direct':                      # Lighting (Direct / Shade)
            _ltypes.add('Direct')
        elif tl == 'shade':
            _ltypes.add('Shade')
        elif tl == 'dry':
            out['dry_present'] = True
        elif tl == 'wet':
            out['wet_present'] = True
        elif tl.startswith('ref'):
            code = t[3:]
            # strip a Munsell swatch code (e.g. M7.5YR) before reading single letters
            code = MSWATCH_RE.sub('', code)
            for ch in code:
                if ch in CARDS:
                    out['cards'].add(CARDS[ch])
            if MSWATCH_RE.search(t[3:]):
                out['cards'].add('Munsell 7.5 YR')
        elif tl == 'yellow':                      # non-standard WhatsApp tag
            out['cards'].add('Yellow Postit')
        elif SUBSHOT_RE.match(t):
            out['subshot'] = t

    # extension can imply processing when the tag is missing
    if out['source'] is None:
        if ext == 'dng':
            out['source'] = 'RAW'
        elif ext in ('jpg', 'jpeg', 'heic'):
            out['source'] = 'POST'
    if out['device'] is None and out['source'] == 'WhatsApp':
        out['device'] = 'WhatsApp'
    # multi-sample: id = joined sample list (a single sample keeps its bare id);
    # mixed lighting (Direct + Shade in one frame) -> 'Mixed'.
    out['id'] = '-'.join(out['samples']) if out['samples'] else None
    # contradictory tags -> blank (never guess which one the shooter meant)
    out['weather'] = next(iter(_weathers)) if len(_weathers) == 1 else None
    out['lighting'] = out['weather']            # legacy alias (= weather)
    out['io'] = next(iter(_ios)) if len(_ios) == 1 else None
    out['light_types'] = sorted(_ltypes)
    out['light_type'] = 'Mixed' if len(_ltypes) > 1 else (out['light_types'][0] if out['light_types'] else None)
    return out


if __name__ == '__main__':
    import csv, sys
    from collections import Counter
    man = list(csv.DictReader(open('manifest.csv')))
    rows = [parse_filename(r['filename']) for r in man if r.get('filename')]

    # --- validate against the spec's own two examples ---
    checks = [
        ('10YR5/2-001-dry-POST-Android-Cloudy-refPYWS.jpg',
         dict(munsell='10YR5/2', id='001', dry=True, wet=False, source='POST',
              device='Android', lighting='Cloudy',
              cards={'Printer paper', 'Yellow Postit', 'WhiBal', 'SpyderChecker'})),
        ('7.5YR4/3-011-dry-wet-RAW-iOS-Sunny-refGYPWSM7.5YR.DNG',
         dict(munsell='7.5YR4/3', id='011', dry=True, wet=True, source='RAW',
              device='iOS', lighting='Sunny',
              cards={'18% Gray', 'Yellow Postit', 'Printer paper', 'WhiBal',
                     'SpyderChecker', 'Munsell 7.5 YR'})),
    ]
    print('=== spec-example validation ===')
    ok = True
    for fn, exp in checks:
        g = parse_filename(fn)
        got = dict(munsell=g['munsell'], id=g['id'], dry=g['dry_present'], wet=g['wet_present'],
                   source=g['source'], device=g['device'], lighting=g['lighting'], cards=g['cards'])
        for k, v in exp.items():
            if got[k] != v:
                ok = False
                print(f'  FAIL {fn}: {k} expected {v!r} got {got[k]!r}')
        print(f'  {"PASS" if all(got[k]==v for k,v in exp.items()) else "FAIL"}  {fn}')

    print('\n=== parsed library (from filename = authoritative) ===')
    print('lighting  :', dict(Counter(r['lighting'] for r in rows)))
    print('source    :', dict(Counter(r['source'] for r in rows)))
    print('device    :', dict(Counter(r['device'] for r in rows)))
    print('dry present:', sum(1 for r in rows if r['dry_present']),
          ' wet present:', sum(1 for r in rows if r['wet_present']),
          ' both:', sum(1 for r in rows if r['dry_present'] and r['wet_present']))
    print('\nreference cards present (count of photos containing each):')
    for c in CARD_ORDER:
        print(f'   {c:18}: {sum(1 for r in rows if c in r["cards"])}')
    print('\nwet soil present x lighting  ("wet in sun" is plentiful):')
    wl = Counter((r['lighting']) for r in rows if r['wet_present'])
    for k in sorted(wl, key=str):
        print(f'   {str(k):10}: {wl[k]}')
    print('\nprinter paper present x lighting ("white paper in sun"):')
    pl = Counter((r['lighting']) for r in rows if 'Printer paper' in r['cards'])
    for k in sorted(pl, key=str):
        print(f'   {str(k):10}: {pl[k]}')
    sys.exit(0 if ok else 1)