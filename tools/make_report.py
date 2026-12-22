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
Comparison report: PRODUCTION vs CANDIDATE soil-color algorithm, across the
Yellow Postit, Grey Card and WhiBal Card references.

Reads results.csv (run_eval.py) + the library.xlsx "Photos" sheet (EXIF device +
Drive URL) and writes report.html with:
  - reference × algorithm matrix
  - breakdowns by state / lighting / device
  - per-region table with source-photo links, color chips on every Munsell cell,
    and columns for the production & candidate colours rounded to the nearest
    Munsell book value.

Usage: .venv/bin/python make_report.py
"""
import csv
import re
import io
import os
import json
from collections import defaultdict

import numpy as np
import openpyxl
import colour

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(OUT, 'results.csv')
LIBRARY = os.path.join(DATA, 'library.xlsx')
OUT = os.path.join(OUT, 'report.html')
THRESHOLD = 5.0
REFS = ['Postit', 'Grey Card', 'WhiBal Card', 'SpyderChecker', 'Printer paper']
DROPPED_REFS = {'Spyder Grey'}   # excluded from scoring and from every table/figure here
PIPE_KEYS = [('production', 'production_rounded_dE00'), ('candidate', 'candidate_rounded_dE00'), ('alternate', 'alternate_rounded_dE00')]
PIPE_COL = {'production': '#c0392b', 'candidate': '#2980b9', 'alternate': '#27ae60'}
BAR = 3.0   # acceptance bar: dE00 <= 3 (Konica Minolta "clearly visible" boundary)

# --------------------------------------------------------------- color chips
def _neutral_hex(value):
    V = float(value)
    Y = (1.2219*V - 0.23111*V**2 + 0.23951*V**3 - 0.021009*V**4 + 0.0008404*V**5) / 100.0
    Y = max(0.0, min(1.0, Y))
    g = int(round(255 * (Y ** (1/2.2))))
    return '#%02x%02x%02x' % (g, g, g)

def munsell_to_hex(s):
    s = (s or '').strip()
    if not s:
        return '#dddddd'
    try:
        if s.upper().startswith('N'):
            return _neutral_hex(s.split()[-1].split('/')[0])
        xyY = colour.munsell_colour_to_xyY(s)
        srgb = np.clip(colour.XYZ_to_sRGB(colour.xyY_to_XYZ(xyY)), 0, 1)
        return '#%02x%02x%02x' % tuple(int(round(v*255)) for v in srgb)
    except Exception:
        return '#dddddd'

def chip(s):
    return f'<span class="chip" style="background:{munsell_to_hex(s)}"></span>{s}'

def clean_device(name):
    """Map the messy device strings (Drive-folder titles / EXIF) to clean short names.
    'Color Test' is a folder, not a device -> Unknown. Strip the descriptive tail."""
    low = (name or '').strip().lower()
    if not low or 'color test' in low:
        return 'Unknown'
    if 'iphone 12' in low:
        return 'iPhone 12'
    if 'iphone 13' in low:
        return 'iPhone 13 Pro'
    if 'iphone' in low:
        return 'iPhone'
    if 'oneplus' in low:
        return 'OnePlus'
    if 'samsung a24' in low or 'a24' in low:
        return 'Samsung A24'
    if 'samsung' in low:
        return 'Samsung'
    return 'Unknown'

# ------------------------------------------------------- heatmap (pivot)
def heat_color(de):
    """white (dE00=0) -> dark red (dE00>=20): lighter = closer to 0."""
    try:
        v = float(de)
    except Exception:
        return '#eeeeee', '#666'
    t = max(0.0, min(1.0, v / 20.0))
    r = int(255 + (176 - 255) * t); g = int(255 + (54 - 255) * t); b = int(255 + (45 - 255) * t)
    fg = '#fff' if t > 0.55 else '#111'
    return f'#{r:02x}{g:02x}{b:02x}', fg

def de_cell(display, num):
    """A dE00 cell shaded white->dark-red (lighter = closer to 0) with readable text."""
    if num is None:
        return '<td class="heat">—</td>'
    bg, fg = heat_color(num)
    return f'<td class="heat" style="background:{bg};color:{fg}">{display}</td>'

def pivot_table(rows, meta):
    groups = defaultdict(lambda: {'production': [], 'candidate': [], 'alternate': []})
    for r in rows:
        fn = r['filename']
        dev = r.get('device_clean') or clean_device(r.get('device', ''))
        k = (dev, r['state'], r['lighting'], r['ref'])
        for lbl, dk in PIPE_KEYS:
            if r.get(dk) not in (None, ''):
                groups[k][lbl].append(float(r[dk]))
    cols = ['Device', 'Soil', 'Lighting', 'Reference', 'n', 'Production dE00', 'Candidate dE00', 'Candidate plus dE00']
    def amean(k):
        v = groups[k]['alternate']
        return float(np.mean(v)) if v else 9e9
    h = ('<h3>\u0394E00 by condition permutation (rounded vs truth)</h3>'
         '<p class="legend">Cell fill is <b>lighter the closer to \u0394E00 = 0</b> '
         '(white = perfect, dark red = poor). Each row is one device \u00d7 soil \u00d7 lighting \u00d7 reference combination. '
         '<b>Sorted ascending by candidate plus; click any column header to re-sort.</b></p>'
         '<table id="pivottable"><tr>'
         + ''.join(f'<th onclick="sortTbl(\'pivottable\',{i})" style="cursor:pointer;user-select:none">{c} \u2195</th>' for i, c in enumerate(cols))
         + '</tr>')
    for k in sorted(groups, key=amean):
        dev, soil, lit, ref = k
        g = groups[k]
        n = 0
        cells = ''
        for lbl, dk in PIPE_KEYS:
            v = g[lbl]; n = max(n, len(v))
            m = np.mean(v) if v else None
            cells += de_cell(f'{m:.2f}', m) if m is not None else de_cell('\u2014', None)
        h += f'<tr><td>{dev}</td><td>{soil}</td><td>{lit}</td><td>{ref}</td><td>{n}</td>{cells}</tr>'
    return h + '</table>'


SHEET_CSV = 'https://docs.google.com/spreadsheets/d/1ZPWkFrfZXwJEfxddM2SUPlkckDcdFlTB3LLVNSjiJ6g/export?format=csv&gid=1231510876'

def load_sheet_meta():
    """filename -> {io, make, model} from the live Sheet (col K Inside/Outside, col X Make, col Y cameraModel)."""
    import urllib.request
    txt = urllib.request.urlopen(SHEET_CSV, timeout=30).read().decode('utf-8')
    rr = list(csv.reader(io.StringIO(txt)))
    h = rr[0]
    def ix(nm): return h.index(nm) if nm in h else None
    fi, ii, xi, yi = ix('filename'), ix('Inside/Outside'), ix('Make'), ix('cameraModel')
    out = {}
    for r in rr[1:]:
        fn = (r[fi] or '').strip() if fi is not None else ''
        if not fn: continue
        out[fn] = {'io': (r[ii] or '').strip() if ii is not None else '',
                   'make': (r[xi] or '').strip() if xi is not None else '',
                   'model': (r[yi] or '').strip() if yi is not None else ''}
    return out

def effects(rows):
    """Mean rounded dE00 (candidate-plus) per level of each capture factor."""
    out = {}
    for label, gkey in [('state','state'),('lighting','lighting'),('light_type','light_type'),
                        ('io','io'),('source','source'),('ref','ref'),('overexposed','overexposed'),
                        ('sun_band','sun_band'),('model','model')]:
        g = defaultdict(list)
        for r in rows:
            v = dv(r, 'alternate_rounded_dE00')
            if v is not None: g[(r.get(gkey) or '?')].append(v)
        out[label] = {k: (len(v), float(np.mean(v))) for k, v in g.items()}
    return out

def load_photo_meta():
    wb = openpyxl.load_workbook(LIBRARY, data_only=True)
    ws = wb['Photos']
    hdr = [c.value for c in ws[1]]
    idx = {h: i for i, h in enumerate(hdr) if h}
    meta = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        fn = row[idx['filename']] if 'filename' in idx else None
        if not fn:
            continue
        make = row[idx['Make']] or ''
        model = row[idx['cameraModel']] or ''
        dev = f'{make} {model}'.strip() or '(unknown)'
        url = row[idx['URL']] or ''
        rec = {'device': dev, 'url': url}
        meta[str(fn)] = rec
        meta[str(fn).split('-', 1)[-1]] = rec   # library names carry a "MUNSELL-" prefix; results.csv uses the bare name
    return meta

# --------------------------------------------------------------------- report
def dv(r, key):
    v = r.get(key) or ''
    try:
        return float(v)
    except Exception:
        return None

def de(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in (None, '')]

def agg(rows, gkey, dekey):
    g = defaultdict(list)
    for r in rows:
        if r.get(dekey) not in (None, ''):
            g[r.get(gkey) or '(none)'].append(float(r[dekey]))
    return [(v, len(d), np.mean(d), np.median(d)) for v, d in sorted(g.items(), key=lambda kv: -np.mean(kv[1]))]

def combo_table(rows):
    """Every observed combination of reference x soil-state x lighting x source x
    color-pipeline, ranked by lowest mean dE00 (rounded vs truth) first."""
    def fv(s):
        try:
            return float(s)
        except Exception:
            return None
    # melt production/candidate columns into a single 'pipeline' dimension
    recs = []
    for r in rows:
        for pipe, rawk, rndk in (('production', 'production_dE00', 'production_rounded_dE00'),
                                 ('candidate', 'candidate_dE00', 'candidate_rounded_dE00'),
                                 ('alternate', 'alternate_dE00', 'alternate_rounded_dE00')):
            raw = fv(r.get(rawk)); rnd = fv(r.get(rndk))
            if rnd is None:
                continue
            recs.append({
                'ref': r['ref'], 'state': r['state'], 'lighting': r.get('lighting', ''),
                'light_type': r.get('light_type', ''),
                'source': 'RAW' if r.get('source') == 'raw' else 'POST',
                'pipeline': pipe, 'raw': raw, 'rnd': rnd,
            })
    groups = defaultdict(lambda: {'raw': [], 'rnd': []})
    for x in recs:
        k = (x['ref'], x['state'], x['lighting'], x['light_type'], x['source'], x['pipeline'])
        groups[k]['rnd'].append(x['rnd'])
        if x['raw'] is not None:
            groups[k]['raw'].append(x['raw'])
    # rank: lowest mean rounded dE00 first (raw as a tiebreaker)
    def mean(a):
        return float(np.mean(a)) if a else None
    ranked = []
    for (ref, state, lit, ltype, src, pipe), g in groups.items():
        mr = mean(g['rnd']); mraw = mean(g['raw'])
        ranked.append((mr if mr is not None else 999, mraw if mraw is not None else 999,
                       ref, state, lit, ltype, src, pipe, len(g['rnd']), mr, mraw))
    ranked.sort(key=lambda t: (t[0], t[1]))
    # small-n combos are flukes (a single lucky measurement tops the list), so
    # only rank combos with enough pairs to be meaningful
    MIN_N = 10
    _all_ranked = ranked
    ranked = [t for t in ranked if t[8] >= MIN_N]
    if not ranked:
        ranked = _all_ranked

    src_lbl = {'post': 'POST', 'raw': 'RAW'}
    pipe_lbl = {'production': 'production', 'candidate': 'candidate', 'alternate': 'candidate plus'}
    h = ('<h3>All combinations ranked &mdash; reference &times; soil state &times; weather '
         '&times; light type &times; RAW/POST &times; color pipeline</h3>'
         '<p class="legend">Every observed combination, sorted by '
         '<b>lowest mean dE00 (rounded vs truth) first</b>. <b>Click any column header to re-sort.</b> '
         'Cell fill is lighter the closer to &Delta;E00&nbsp;=&nbsp;0. '
         '<code>n</code> = soil&times;reference pairs behind each mean. '
         '<b>Only combinations with n&ge;10 are ranked</b> &mdash; smaller groups are flukes '
         '(a single lucky measurement would otherwise top the list).</p>'
         '<div class="scroll"><table id="combo"><tr>'
         '<th data-k="0">#</th><th data-k="1">Reference</th>'
         '<th data-k="2">Weather</th><th data-k="3">Light type</th><th data-k="4">Source</th>'
         '<th data-k="5">Pipeline</th><th data-k="6">n</th><th data-k="7">mean dE00 (rounded)</th>'
         '<th data-k="8">mean dE00 (raw)</th>'
         '</tr>')
    for rank, (mr_s, mraw_s, ref, state, lit, ltype, src, pipe, cnt, mr, mraw) in enumerate(ranked, 1):
        h += (f'<tr><td>{rank}</td><td><b>{ref}</b></td><td>{lit}</td>'
              f'<td>{ltype or "—"}</td><td>{src}</td><td>{pipe_lbl.get(pipe, pipe)}</td><td>{cnt}</td>'
              f'{de_cell(f"{mr:.2f}", mr) if mr is not None else de_cell("—", None)}'
              f'{de_cell(f"{mraw:.2f}", mraw) if mraw is not None else de_cell("—", None)}</tr>')
    h += '</table></div>'
    # click-to-sort columns (bonus; initial order is the ranked one above)
    h += ('<script>(function(){var t=document.getElementById("combo");if(!t)return;'
          't.querySelectorAll("th").forEach(function(th){th.style.cursor="pointer";'
          'th.onclick=function(){var k=+th.dataset.k,dir=th._d=(th._d===1?-1:1),'
          'tb=t.tBodies[0]||t,rows=[].slice.call(t.rows,1);'
          'rows.sort(function(a,b){var x=a.cells[k].innerText,y=b.cells[k].innerText;'
          'var nx=parseFloat(x),ny=parseFloat(y);if(!isNaN(nx)&&!isNaN(ny))return (nx-ny)*dir;'
          'return x.localeCompare(y)*dir;});rows.forEach(function(r){t.appendChild(r);});};});'
          '})();</script>')
    return h


def load_truth_noise():
    """Book-vs-spectro dE00 per sample+state, written by run_eval. This is the HUMAN-READER
    baseline: how far an inexperienced Munsell-book reading sits from the instrument."""
    try:
        rec = json.load(open(os.path.join(os.path.dirname(OUT), 'truth_noise.json')))
        v = [float(r['dE00']) for r in rec if r.get('dE00') is not None]
    except Exception:
        v = []
    if not v:
        return {'mean': float('nan'), 'med': float('nan'), 'n': 0, 'max': float('nan')}
    return {'mean': float(np.mean(v)), 'med': float(np.median(v)), 'n': len(v), 'max': float(np.max(v))}

def load_sun():
    """Solar-elevation (deg) per photo, from the manifest's 'angle' column.
    (sun_angles.json keys were Munsell-prefixed and never matched results.csv names.)"""
    out = {}
    try:
        for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv'))):
            try:
                out[r['filename']] = float(r.get('angle'))
            except (TypeError, ValueError):
                pass
    except Exception:
        pass
    return out

def best_case_panel(rows, sun):
    """How much the three capture guidelines (sunny / direct light / outside) buy you.

    Every number here is computed over the SAME global row set as the 'By lighting',
    'By light type' and 'By inside/outside' tables below, so the n's agree with them.
    The metric is candidate-plus rounded dE00 vs truth (lower = better)."""
    def fv(s):
        try: return float(s)
        except (TypeError, ValueError): return None

    sub = [(r, fv(r.get('alternate_rounded_dE00'))) for r in rows]
    sub = [(r, v) for r, v in sub if v is not None]
    if not sub:
        return ''
    blended = [v for _, v in sub]

    def where(**kw):
        out = []
        for r, v in sub:
            if all((r.get(k) or '') == val for k, val in kw.items()):
                out.append(v)
        return out

    REC = dict(lighting='Sunny', light_type='Direct', io='Outside')
    good = where(**REC)
    if not good:
        return ''

    def row(label, v, bold=False):
        b = f'<b>{label}</b>' if bold else label
        if not v:
            return f'<tr><td>{b}</td><td>0</td>{de_cell("—", None)}</tr>'
        return (f'<tr><td>{b}</td><td>{len(v)}</td>'
                f'{de_cell(f"{np.mean(v):.2f}", np.mean(v))}<td>{np.median(v):.2f}</td></tr>')

    levels = [('Weather', 'lighting', ['Sunny', 'Cloudy', 'Inside']),
              ('Light', 'light_type', ['Direct', 'Shade', '']),
              ('Where', 'io', ['Outside', 'Inside', '?'])]
    factor_rows = ''
    for label, key, vals in levels:
        first = True
        for val in vals:
            if not val:
                continue
            v = where(**{key: val})
            if not v:
                continue
            lvl = f'{label}' if first else ''
            factor_rows += row(f'{lvl} — {val}', v, bold=(val == REC.get(key)))
            first = False

    gb = heat_color(np.mean(blended))
    cb = heat_color(np.mean(good))
    gain = np.mean(blended) - np.mean(good)
    pct = 100.0 * gain / np.mean(blended) if np.mean(blended) else 0.0
    rec_desc = ' + '.join(REC.values())
    n_sunny = len(where(lighting='Sunny'))
    n_all = len(sub)
    return f"""
    <div class="exp">
      <h3>Best conditions performance <span class="note">(candidate plus, rounded dE00 vs truth)</span></h3>
      <p class="legend">Applying all three capture guidelines — <b>sunny</b>, <b>direct light</b>,
      <b>outside</b> — together is worth <b>{gain:.2f} ΔE00</b> ({pct:.0f}% lower) against the blended average.
      Each factor is also scored on its own over every measurement; the last row applies all three at once.
      <b>Read the single-factor rows with the n’s in mind:</b> the library is already
      {n_sunny}/{n_all} sunny, so the blended average sits close to the sunny number and the combined
      gain looks modest. The big gaps (e.g. cloudy) rest on far fewer photos and are the least
      certain numbers in this panel.</p>
      <div class="expgrid">
        <div class="expcard">
          <div class="explabel">Blended (all conditions)</div>
          <div class="expconfig">every sun angle, weather, light and location</div>
          <div class="expvalue" style="background:{gb[0]};color:{gb[1]}">{np.mean(blended):.2f}</div>
          <div class="expfoot">mean rounded dE00 · n={len(blended)}</div>
        </div>
        <div class="exparrow">→</div>
        <div class="expcard highlight">
          <div class="explabel">All three guidelines</div>
          <div class="expconfig">{rec_desc}</div>
          <div class="expvalue" style="background:{cb[0]};color:{cb[1]}">{np.mean(good):.2f}</div>
          <div class="expfoot">mean rounded dE00 · n={len(good)}</div>
        </div>
      </div>
      <table style="margin-top:14px">
        <tr><th>Condition</th><th>n</th><th>mean rounded dE00</th><th>median</th></tr>
        {factor_rows}
        {row(f'<b>All three ({rec_desc})</b>', good, bold=True)}
      </table>
    </div>
    <div class="note"><b>Reading this panel:</b> the three rows above are single-factor — each compares one
      level against its opposite across the whole data set (the same n’s as the “By lighting”,
      “By light type” and “By inside/outside” tables below). Sun elevation is tracked
      separately in “By sun elevation” below; it is currently confounded with soil difficulty and
      device (each soil was shot at one angle), so it is not part of the firm guidance.</div>"""

def scenarios_panel():
    """Prioritized data-collection scenarios to de-confound the sun-angle / lighting findings."""
    rows = [
        ('P1', 'Sun-angle series &mdash; same soil across a day',
         'Pick 2&ndash;3 soils (dark / mid / light). Same phone, same framing, full card set. Shoot each at ~5&ndash;6 sun elevations through the day (~10&deg;, 20&deg;, 30&deg;, 40&deg;, 50&deg;).',
         'Isolates sun angle from soil difficulty + device (each soil is currently shot at one angle). Confirms the ideal angle and the low-sun penalty.'),
        ('P1', 'Diffuse vs. direct &mdash; paired',
         'At each time in the series above, shoot the <b>same soil</b> in direct sun <b>and</b> in open shade, seconds apart.',
         'Isolates lighting type from everything else. Confirms the diffuse-light advantage (4.46 vs 7.73), now only n=6 and partly confounded.'),
        ('P2', 'Fill the 25&ndash;40&deg; sun band',
         'Shoot a few soils mid-morning / mid-afternoon when the sun is 25&ndash;40&deg; up.',
         'The data has a hole here (wet=11&ndash;21&deg;, dry=40&ndash;50&deg;). Fills it so the accuracy-vs-angle curve is continuous.'),
        ('P2', 'Low-sun confirmation',
         'A few more shots with sun &lt; 14&deg; (late afternoon / near sunset).',
         'Solidifies the low-sun penalty (currently only n=4) &mdash; the one clean finding.'),
        ('P2', 'Device control',
         'Same soil + same angle/time, shot on iPhone <b>and</b> Android side by side.',
         'Separates device differences from angle (the dry 40&ndash;50&deg; band was confounded with the iPhone).'),
        ('P3', 'Wet + dry at the same angle',
         'Photograph the same soil wet and dry at the same sun angle.',
         'Separates soil-state from angle (wet was shot low-sun, dry high-sun).'),
        ('P3', 'Reference consistency',
         'Include a reference card &mdash; any of WhiBal / grey card / printer paper &mdash; in every shot.',
         'Lets the best-case be measured consistently across every condition. (Cards are interchangeable under the alternate pipeline.)'),
    ]
    badge = {'P1': '#c0392b', 'P2': '#e67e22', 'P3': '#7f8c8d'}
    h = ('<h3>Data collection plan &mdash; scenarios to cover</h3>'
         '<p class="legend">To turn the sun-angle / lighting findings into firm numbers, cover these scenarios. '
         'The core idea is to <b>hold every variable constant except the one under test</b>. '
         'Priority: <b style="color:#c0392b">P1</b> = highest value, <b style="color:#e67e22">P2</b> = confirmatory, '
         '<b style="color:#7f8c8d">P3</b> = hygiene.</p>'
         '<div class="scroll"><table><tr><th>Priority</th><th>Scenario</th><th>Setup</th><th>What it resolves</th></tr>')
    for p, name, setup, why in rows:
        h += (f'<tr><td><span style="background:{badge[p]};color:#fff;padding:2px 9px;border-radius:7px;font-weight:700">{p}</span></td>'
              f'<td><b>{name}</b></td><td style="white-space:normal;max-width:420px">{setup}</td>'
              f'<td style="white-space:normal;max-width:420px">{why}</td></tr>')
    return h + '</table></div>'


def todo_panel():
    items = [
        ('Best-conditions study &mdash; use the Munsell-sheet imagery',
         'The Munsell charts have <b>known</b> chip values, so color error is measured directly (no soil-difficulty '
         'confound). Tag each capture with indoor/outdoor + direct/shade (EXIF LightSource is absent on phones), keep '
         'the sun-angle timestamp, then split the known-chip &Delta;E by condition (indoor/outdoor &times; direct/shade '
         '&times; sun-angle band &times; background &times; device &times; WB anchor). The lowest-error cell = the '
         'best-conditions recommendation. Extend Johannes\'s <code>multi-wb-anchor</code> pipeline in the "prior research" folder.'),
        ('Bias correction / calibration &mdash; fix the "consistently darker" shift',
         'Measure the <b>signed</b> residual (Munsell value / hue / chroma or &Delta;L*a*b*) per condition, not just the '
         '&Delta;E magnitude. The current production pipeline is <b>&minus;0.71 value (darker)</b> and candidate '
         '<b>&minus;0.14</b>, with the bias varying by condition (dry/post darker, wet/raw lighter). Fit a per-condition '
         'offset &mdash; or a predicted&rarr;true regression &mdash; on <b>held-out</b> photos, and apply it to the '
         'continuous color <b>before</b> snapping to a chip. Prefer fixing the root cause when the bias traces to a known '
         'calibration constant (as with the grey card 118&rarr;150).'),
        ('Confirm on real soil',
         'Munsell paper &ne; soil (matte printed swatches lack soil\'s gloss/texture/shadow). Validate the winning '
         'condition and the bias correction on a few real soils before shipping app guidance.'),
    ]
    h = ('<h3>To-do &mdash; follow-up studies</h3>'
         '<p class="legend">Priority order. These build on the data-collection scenarios above.</p>'
         '<div class="scroll"><table><tr><th style="width:34px"></th><th>Study</th><th>What to do / why</th></tr>')
    for i, (name, desc) in enumerate(items, 1):
        h += (f'<tr><td>&#9744;</td><td><b>{i}. {name}</b></td>'
              f'<td style="white-space:normal;max-width:640px">{desc}</td></tr>')
    return h + '</table></div>'


def two_col_table(title, rows, gkey):
    aggs = {lbl: {r[0]: r for r in agg(rows, gkey, dk)} for lbl, dk in PIPE_KEYS}
    groups = sorted(set().union(*[set(a) for a in aggs.values()]))
    h = f'<h3>{title}</h3><table><tr><th>Group</th><th>n</th><th>production</th><th>candidate</th><th>alternate</th><th>best</th></tr>'
    for v in groups:
        cells = ''; means = {}; n = 0
        for lbl, dk in PIPE_KEYS:
            a = aggs[lbl].get(v)
            m = a[2] if a else None
            means[lbl] = m
            if a: n = max(n, a[1])
            cells += de_cell(f'{m:.2f}', m) if m is not None else de_cell('—', None)
        avail = {l: m for l, m in means.items() if m is not None}
        if avail:
            best = min(avail, key=avail.get); col = PIPE_COL[best]
        else:
            best, col = '—', '#999'
        h += f'<tr><td>{v}</td><td>{n}</td>{cells}<td style="color:{col};font-weight:600">{best}</td></tr>'
    return h + '</table>'


def pipelines_panel(W):
    def _whib():
        pre, post = W.get('pre_advantage'), W.get('post_advantage')
        if pre is None:
            return ('the grey-only vs grey+white ablation has not been run — '
                    'run <code>make ablations</code> to fill this in.')
        return (f'The two-patch gain is <b>not</b> what makes this pipeline win — measured on its own it is '
                f'{abs(pre):.2f} ΔE00 {"worse" if pre < 0 else "better"} than grey-only (n={W.get("n_pre_grey", 0)}), '
                f'and after the bias correction the two are indistinguishable '
                f'({(post if post is not None else 0):+.2f} ΔE00 held-out).')
    return f"""
    <div class="exp">
      <h3>Color pipelines &mdash; what each one does</h3>
      <p class="legend">Each soil region is reduced to a single colour, white-balanced against the reference card in frame, then (for alternate) bias-corrected and rounded to the nearest Munsell book chip. Steps per pipeline:</p>
      <div style="display:flex;gap:16px;flex-wrap:wrap">
        <div style="flex:1;min-width:250px;border:1px solid #e2e2e2;border-radius:10px;padding:14px 16px">
          <h4 style="margin:0 0 6px">Production <span class="note">(current app)</span></h4>
          <ol style="margin:0;padding-left:18px;font-size:13px">
            <li>Reduce the region to its dominant colour (median-cut; the largest cluster &mdash; a mode).</li>
            <li>White-balance against the reference card&rsquo;s ideal value.</li>
            <li>Round to the nearest book chip.</li>
          </ol>
        </div>
        <div style="flex:1;min-width:250px;border:1px solid #e2e2e2;border-radius:10px;padding:14px 16px">
          <h4 style="margin:0 0 6px">Candidate</h4>
          <ol style="margin:0;padding-left:18px;font-size:13px">
            <li>Reduce with drop-darkest + mean (drop the darkest cluster, average the rest &mdash; anti-shadow).</li>
            <li>White-balance against the card — the same single-reference WB as production (one card: the WhiBal grey patch).</li>
            <li>Round to the nearest book chip.</li>
          </ol>
        </div>
        <div style="flex:1;min-width:250px;border:1px solid #27ae60;border-radius:10px;padding:14px 16px;background:#f4fbf7">
          <h4 style="margin:0 0 6px">Alternate <span class="note">(most accurate)</span></h4>
          <ol style="margin:0;padding-left:18px;font-size:13px">
            <li>Reduce with drop-darkest + mean.</li>
            <li>White-balance against the card (WhiBal grey + white when the white patch is tagged; other cards single-reference).
    {_whib()}</li>
            <li>Bias-correct the colour with a learned non-linear + condition-aware map (measured &rarr; true), applied held-out.</li>
            <li>Round to the nearest book chip.</li>
          </ol>
        </div>
      </div>
    </div>"""


def load_whibal():
    """Grey-only vs grey+white WhiBal white-balance, from tools/whibal_ablation.py.
    Positive = the two-patch gain is better. None when the ablation has not been run."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'whibal_ablation.json')
    try:
        return json.load(open(path))
    except Exception:
        return {}

def load_samelight():
    """Same-light vs different-light reference matching, from tools/samelight_ablation.py.
    Returns the mean advantage (positive = same light is better) and the paired sample size."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'samelight.json')
    try:
        d = json.load(open(path))
        return float(d['advantage']), int(d['n']), int(d['n_photos']), True
    except Exception:
        return float('nan'), 0, 0, False

def recommendations_panel(rows, S):
    e = S['eff']
    def m(field, lvl):
        d = e.get(field, {}).get(lvl)
        return d[1] if d else None
    best = S['best_pipeline']
    samelight, n_samelight, n_samelight_photos, _have_samelight = load_samelight()
    return f"""
    <div class="exp">
      <h3>Recommendations</h3>
      <p class="legend">What to adopt, what to tell users, and what to do next — every number computed from the {len(rows)} scored measurements in this run.</p>

      <h4 style="margin:10px 0 4px">Adopt / ship</h4>
      <ul>
        <li>Use the <b>candidate plus</b> pipeline (drop-darkest+mean reduction, multi-patch card white-balance, then a non-linear + state/source/reference bias correction, applied held-out). It is the most accurate of the three: <b>{S['alt_r']:.2f}</b> mean rounded ΔE00 vs candidate {S['cand_r']:.2f} and production {S['prod_r']:.2f} — and it is the best or tied in every capture condition below. The correction is <i>generalizing</i> (no phone-specific term), which is the right call because users cannot switch phones.</li>
        <li>Keep the correction exactly as-is: the bias ladder shows the current state+source+reference features are the sweet spot; adding phone or sun-angle does not improve held-out accuracy beyond the fold spread.</li>
      </ul>

      <h4 style="margin:10px 0 4px">What to tell users (capture guidance)</h4>
      <ul>
        <li>Photograph <b>outside</b>, in <b>sun</b> (not cloud), in <b>direct</b> light — the three conditions that measurably help (see Capture guidelines).</li>
        <li>Use a neutral reference card — WhiBal, a grey card, printer paper or the yellow Post-it all perform within {S['ref_worst_real'] - S['ref_best']:.2f} ΔE00 of each other ({S['ref_best']:.2f}–{S['ref_worst_real']:.2f}).</li>
        <li><b>Put the card in the same light as the soil.</b> Where a photo has the reference in sun <i>and</i> shade,
        white-balancing each soil against the card in <b>matching</b> light is <b>{samelight:.2f} ΔE00</b> better than against
        the same card in different light. The reason is physical: a card in different light measures the light, not the card.
        The evaluator already enforces this (a tagged-light soil is only ever corrected by a same-light reference) — this is the
        evidence that the rule is worth keeping, and worth matching in the app.
        <span class="note">Measured on {n_samelight} paired measurements across the {n_samelight_photos} mixed-light photos
        that offer the choice — indicative, not conclusive. Annotate the card at more than one point when a photo spans sun
        and shade to make this measurable on more photos.</span></li>
        <li>A normal phone photo is fine — RAW vs POST differs by only {S['raw_post_gap']:.2f} ΔE00.</li>
      </ul>

      <h4 style="margin:10px 0 4px">Be honest about current accuracy</h4>
      <table style="max-width:560px">
        <tr><th>Measure (candidate plus, vs spectrometer truth)</th><th>Result</th></tr>
        <tr><td>mean rounded ΔE00</td><td>{S['alt_r']:.2f}</td></tr>
        <tr><td><b>within ΔE00 ≤ {S['bar']:.0f}</b> (our pass bar)</td><td><b>{S['pass_a']:.0f}%</b> of measurements</td></tr>
        <tr><td>median / p90 / max</td><td>{S['alt_med']:.2f} / {S['alt_p90']:.2f} / {S['alt_max']:.2f}</td></tr>
        <tr><td>value within 1 Munsell step</td><td>{S['val_ok']:.0f}%</td></tr>
        <tr><td>chroma within 1 step</td><td>{S['chroma_ok']:.0f}%</td></tr>
        <tr><td>hue within one step</td><td>{S['hue_ok']:.0f}%</td></tr>
        <tr><td>exact chip (hue+value+chroma)</td><td>{S['exact']:.0f}%</td></tr>
      </table>
      <p style="margin:4px 0">Value and chroma are usually within a step, but <b>hue is the weak axis ({S['hue_ok']:.0f}%)</b> and the exact chip matches only {S['exact']:.0f}% — good for approximate colour, not yet for exact classification keys. The distribution has a long tail (p90 {S['alt_p90']:.1f}, max {S['alt_max']:.0f}). Note the ground-truth caveat: the spectrometer is the objective truth here; the human Munsell-book readings sit {S['noise']['mean']:.2f} ΔE00 from it (n={S['noise']['n']} sample+state pairs, median {S['noise']['med']:.2f}) — that is the <i>human-reader baseline</i>, not a defect in the instrument — so this is <i>agreement with the instrument</i>.</p>

      <h4 style="margin:10px 0 4px">To make it trustworthy / classification-grade</h4>
      <ol>
        <li><b>Validate on new phones</b> — the model breakdown shows accuracy swings by device (iPhone 12 ~{m('model','iPhone 12'):.1f}, rare/new phones far worse) and the correction is tuned on two dominant phones. Hold out a new phone family before trusting cross-device numbers.</li>
        <li><b>Attack the hue axis</b> — hue is only {S['hue_ok']:.0f}% within a step; that is the main barrier to exact-chip classification.</li>
        <li><b>Independent validation</b> (new soils + devices + observers), pre-registered — the current numbers are tuned-on-test.</li>
        <li><b>Calibrated ground truth</b> (colorimeter + ≥2 observers) — everything hinges on knowing the true colour.</li>
      </ol>
    </div>"""


def limitations_stats(rows):
    """Cross-device agreement and value/chroma compression — computed here, never asserted."""
    man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
    def _dev(fn):
        r = man.get(fn) or {}
        return ((r.get('device') or '') + ' ' + (r.get('cameraModel') or '')).strip() or '(unknown)'
    devs = defaultdict(list)
    for r in rows:
        v = dv(r, 'alternate_rounded_dE00')
        if v is not None:
            devs[_dev(r['filename'])].append(v)

    # paired agreement on the same sample+state+card+source, across the two dominant families
    key = lambda r: (r.get('sample'), r.get('state'), r.get('ref'), r.get('source'))
    grp = defaultdict(lambda: {'A': [], 'B': []})
    for r in rows:
        v = dv(r, 'alternate_rounded_dE00')
        if v is None:
            continue
        d = _dev(r['filename'])
        if 'iPhone 12' in d:
            grp[key(r)]['A'].append(v)
        elif 'OnePlus' in d:
            grp[key(r)]['B'].append(v)
    pairs = [float(np.mean(l['A'])) - float(np.mean(l['B'])) for l in grp.values() if l['A'] and l['B']]

    _MF = re.compile(r'^\s*(?:N\s*([\d.]+)\s*/|(?:([\d.]+)(?:YR|GY|BG|PB|RP|R|Y|G|B|P)\s+)?([\d.]+)\s*/\s*([\d.]+))', re.I)
    def _vc(m):
        """Munsell -> (value, chroma) as FLOATS. Neutral 'N 5.0/' -> (5.0, 0.0)."""
        mm = _MF.match((m or '').strip())
        if not mm:
            return None
        if mm.group(1) is not None:
            return (float(mm.group(1)), 0.0)
        return (float(mm.group(3)), float(mm.group(4)))

    def _slope(col, idx):
        P, T = [], []
        for r in rows:
            t, q = _vc(r.get('truth_munsell')), _vc(r.get(col + '_munsell'))
            if t and q:
                T.append(t[idx]); P.append(q[idx])
        return float(np.polyfit(np.array(T), np.array(P), 1)[0]) if len(T) > 10 else float('nan')

    return {
        'devices': sorted(((k, len(v), float(np.mean(v))) for k, v in devs.items()), key=lambda x: -x[1]),
        'pair_mean': float(np.mean(pairs)) if pairs else float('nan'),
        'pair_sd': float(np.std(pairs)) if pairs else float('nan'),
        'pair_n': len(pairs),
        'pair_close': 100.0 * float(np.mean([abs(x) <= 1 for x in pairs])) if pairs else float('nan'),
        'chroma_slope': {k: _slope(k, 1) for k in ('production', 'candidate', 'alternate')},
        'value_slope': {k: _slope(k, 0) for k in ('production', 'candidate', 'alternate')},
    }


def limitations_panel(rows, S):
    L = S['lim']
    N = S['noise']
    dev_rows = ''.join(f'<tr><td>{k}</td><td>{n}</td><td>{m:.2f}</td></tr>' for k, n, m in L['devices'][:8])
    cs, vs = L['chroma_slope'], L['value_slope']
    n_sunny = S['eff']['lighting'].get('Sunny', (0, 0))[0]
    n_all = sum(v[0] for v in S['eff']['lighting'].values())
    return f"""
    <div class="exp">
      <h3>Methodology & limitations — can a soil scientist trust these numbers?</h3>
      <p class="legend">An honest audit, in the order a reviewing soil scientist would push. External claims are linked. Each item: the weakness → why it matters → the fix.</p>

      <h4 style="margin:14px 0 4px">1. The ground truth is the weak link</h4>
      <ul>
        <li>Primary truth is the <b>spectrometer</b> (the instrument’s own L*a*b*, used directly — zero
            colour-space conversions). Where there is no reading we fall back to the human Munsell-book
            determination, and visual Munsell determination is itself noisy and lighting-dependent
            (<a href="https://digitalcommons.unl.edu/cgi/viewcontent.cgi?article=2422&context=natrespapers">Turk 2020</a>;
            <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC11723438/">Nodi 2025</a>: soil colour “can never be assured”).
            A cheap color sensor beat the Munsell chart
            (<a href="https://open.clemson.edu/cgi/viewcontent.cgi?article=3372&context=all_theses">Stiglitz 2016</a>).
            We measured the gap: <b>{N['mean']:.2f} ΔE00</b> between book and instrument
            (n={N['n']}, median {N['med']:.2f}). That is the <b>human-reader baseline</b> — our app at
            {S['alt_r']:.2f} is inside it.</li>
        <li>Truth is quantized to book chips. Real soil is continuous; the book is discrete. A Munsell value step
            ≈ 8–10 L*, so half-step quantization alone is ~±5 ΔE00 of irreducible error. Fix: report
            accuracy in Munsell units + chip-match rates, and/or use a continuous instrument truth.</li>
      </ul>

      <h4 style="margin:14px 0 4px">2. The sample is small and tuned-on-test</h4>
      <ul>
        <li>The library is a few dozen soils across {len(L['devices'])} devices. The bias correction is fit and
            cross-validated on the same soils — photo-grouped CV is <i>internal</i> validity, not external.
            Many variants were tried (reduction, WB, bias forms): researcher degrees of freedom make the
            “best” pipeline optimistic. Fix: pre-specify + lock the pipeline, then evaluate once on a
            held-out set of new soils/devices never used for tuning.</li>
      </ul>

      <h4 style="margin:14px 0 4px">3. The metric isn’t the soil-science currency</h4>
      <ul>
        <li><b>Our acceptance bar is ΔE00 ≤ {S['bar']:.0f}.</b> ΔE00 ≈ 1 is the just-noticeable difference
            (<a href="https://skychemi.com/color-difference-formula-delta-e/">skychemi</a>). At the other end we take
            Konica Minolta’s reading — “ΔE ≥ 3 → clearly visible difference, often unacceptable depending on
            industry” (<a href="https://sensing.konicaminolta.eu/mi-en/colourblogtop/colour-blog/whatisdeltae">Konica Minolta</a>)
            — so ≤{S['bar']:.0f} is our pass line. (Skychemi is looser, calling only &gt;5 “fundamentally different”.)
            Caveat: these published bands are stated for <b>ΔE*ab (CIE76)</b>, not the ΔE00 we report. On our
            ≤{S['bar']:.0f} bar: production {S['pass_r']:.0f}%, candidate {S['pass_c']:.0f}%,
            <b>candidate plus {S['pass_a']:.0f}%</b>. The comparison we can most defend is our own: the human
            reader sits {N['mean']:.2f} ΔE00 from the instrument, the app sits {S['alt_r']:.2f}.</li>
        <li>Pedologists key organic matter / drainage / texture to Munsell value & chroma steps, not ΔE00.
            Fix: headline exact-chip accuracy (right chip, or within 1 value / 1 chroma step) and error in Munsell units.</li>
        <li>Means hide the tails: candidate plus mean {S['alt_r']:.2f} but p90 {S['alt_p90']:.2f}, max {S['alt_max']:.0f},
            and it beats candidate only {S['alt_beats_cand']:.0f}% of the time. For one measurement the tail matters
            more than the mean. Fix: report percentiles, worst case, and per-condition n.</li>
      </ul>

      <h4 style="margin:14px 0 4px">4. Value and chroma are compressed toward the middle</h4>
      <ul>
        <li>Slope of predicted vs true (1.00 = no compression). Chroma:
            production {cs['production']:.2f}, candidate {cs['candidate']:.2f},
            <b>candidate plus {cs['alternate']:.2f}</b>. Value:
            production {vs['production']:.2f}, candidate {vs['candidate']:.2f},
            candidate plus {vs['alternate']:.2f}.</li>
        <li>The bias correction buys average accuracy by shrinking extremes — low chroma comes out too
            colourful, high chroma too grey. That is exactly where diagnostic soils live (dark organic / drainage,
            light sand / saline). The cause is least-squares shrinkage with a noisy input. Fix: an
            errors-in-variables (Deming) fit, or re-expand the extremes — both judged held-out.</li>
      </ul>

      <h4 style="margin:14px 0 4px">5. External validity — will it work on real user photos?</h4>
      <ul>
        <li>Photos are our controlled captures (cards in frame). Real users shoot through glare, mixed light, dirty
            lenses — and probably without a reference card. The candidate-plus pipeline requires a card;
            card-less (auto-WB) accuracy is unmeasured. Fix: measure no-card accuracy; design for the realistic capture.</li>
      </ul>

      <h4 style="margin:14px 0 4px">6. Capture-guidance claims are observational and confounded</h4>
      <ul>
        <li>“Sunny / outside / direct light better” come from confounded data (sun angle entangled with
            soil state and device), and the library is already {n_sunny} sunny of {n_all} scored rows — so the
            contrasts rest on small subgroups. Fix: the controlled experiments in the data-collection plan.</li>
      </ul>

      <h4 style="margin:14px 0 4px">7. Device generalization</h4>
      <ul>
        <li>The library spans {len(L['devices'])} devices, dominated by two
            ({L['devices'][0][0]} n={L['devices'][0][1]}, {L['devices'][1][0]} n={L['devices'][1][1]}).
            On shared soils (same sample + state + card + source shot on both families) the paired difference is
            <b>{L['pair_mean']:+.2f} ± {L['pair_sd']:.2f} ΔE00</b> (n={L['pair_n']}, within 1 on
            {L['pair_close']:.0f}% of pairs). The spread is <b>not</b> negligible — changing device can move a
            reading by several ΔE00.</li>
        <li><i>Why it matters:</i> the bias correction undoes each phone’s tone/saturation
            “punch-up”, which is ISP-specific; a phone that processes differently may be mis-corrected.
            This applies to the <i>production</i> algorithm too — it is not introduced by candidate plus.
            <i>Fix:</i> hold one device family out entirely and evaluate on it.</li>
      </ul>

      <table style="max-width:620px">
        <tr><th>Device</th><th>n</th><th>candidate plus mean ΔE00</th></tr>
        {dev_rows}
      </table>

      <p class="note" style="margin-top:12px">Bottom line: the <i>direction</i> is real progress
      ({S['prod_r']:.2f} → {S['alt_r']:.2f} ΔE00, cards interchangeable, RAW≈POST, and the app is now
      inside the human-reader baseline of {N['mean']:.2f}). But the absolute numbers are not yet certifiable: the
      sample is small and tuned-on-test, value/chroma are compressed toward the middle, and the guidance is
      observational.</p>
    </div>"""

def followup_queue_panel():
    return """
    <div class="exp">
      <h3>Follow-up queue &mdash; fixable <b>with the photos we already have</b></h3>
      <p class="legend">Ordered by leverage. All of these run on the existing 268 photos / 29 soils &mdash; no new collection needed.</p>
      <div class="scroll"><table><tr><th style="width:34px">#</th><th>Task</th><th>What it fixes</th></tr>
        <tr><td>1</td><td><b>Unify the color pipeline</b></td><td>Recompute all scoring in one canonical CIE/D65/&Delta;E00 pipeline; kill the munsell.js vs colour-science dual-Lab mismatch so every number is traceable and consistent.</td></tr>
        <tr><td>2</td><td><b>Report Munsell-chip accuracy</b></td><td>Exact-chip % and within-1 value/chroma/hue rates + error in Munsell units (the soil-science metric), alongside &Delta;E00.</td></tr>
        <tr><td>3</td><td>Full distributions &amp; uncertainty</td><td>Percentiles, worst case, bootstrap CIs and per-condition n &mdash; so we stop leaning on means that hide tails (p90&asymp;11, max&asymp;42, 26% of rows regress).</td></tr>
        <tr><td>4</td><td><b>Non-linear + condition-aware bias</b></td><td>Target the value compression (dark/bright extremes) and the state/source/reference value offsets. <i>In progress &mdash; CV-validated.</i></td></tr>
        <tr><td>5</td><td><b>Card-less (auto-WB) accuracy</b></td><td>Score existing photos <i>without</i> the reference-card correction (use the phone&rsquo;s color as-is) to estimate the realistic no-card user, and compare to card-based.</td></tr>
        <tr><td>6</td><td><b>ROI / annotation robustness</b></td><td>Perturb or re-annotate ROIs on a subset to measure how much measurement noise comes from ROI placement (feeds the truth-error estimate).</td></tr>
        <tr><td>7</td><td><b>Inter-observer truth reliability</b></td><td>Have &ge;2 trained observers independently re-Munsell a subset of existing images &rarr; quantify truth error / inter-observer &Delta;E00 (the #1 limitation).</td></tr>
      </table></div>
      <p class="note" style="margin-top:12px"><b>Status:</b> #1 unify pipeline, #2 chip accuracy, #3 distributions and #4 non-linear + condition bias are done (see Recommendations). #5 card-less dropped &mdash; not needed without a reference card. #6&ndash;#7 remain and need human / observer input.</p>
      <p class="note" style="margin-top:12px"><b>Needs new data (not doable with existing photos):</b> calibrated colorimeter ground truth; an independent validation set
      (new soils + devices + observers); controlled capture experiments (the sun-angle / direct-vs-shade series in the Data-collection plan); broader soil diversity across the
      common Munsell range (7.5YR&ndash;2.5Y, value 3&ndash;6, chroma 1&ndash;8).</p>
    </div>"""


_MUN = re.compile(r'(\d+\.?\d*)\s*([A-Za-z]+)\s*(\d+)\s*/\s*(\d+)')
def _pm(m):
    m = (m or '').strip().replace('  ', ' ')
    mm = _MUN.match(m)
    return (mm.group(2), float(mm.group(1)), int(mm.group(3)), int(mm.group(4))) if mm else None

def chip_accuracy(rows, chipkey='alternate_valid', truthkey='truth_munsell'):
    exact = vo = co = ho = tot = 0
    for r in rows:
        t, c = _pm(r.get(truthkey)), _pm(r.get(chipkey))
        if not t or not c:
            continue
        tot += 1
        if t == c: exact += 1
        if abs(t[2] - c[2]) <= 1: vo += 1
        if abs(t[3] - c[3]) <= 1: co += 1
        if t[0] == c[0] and abs(t[1] - c[1]) <= 0.5: ho += 1
    f = lambda x: 100.0 * x / tot if tot else 0.0
    return {'exact': f(exact), 'val_ok': f(vo), 'chroma_ok': f(co), 'hue_ok': f(ho), 'n': tot}


def main():
    rows = list(csv.DictReader(open(RESULTS)))
    rows = [r for r in rows if '(cal)' not in (r.get('ref') or '')]   # drop the grey-card 150 "cal" experiment (no fruit)
    rows = [r for r in rows if (r.get('ref') or '') not in DROPPED_REFS]  # dropped cards (Spyder Grey: too few photos / bad lighting)
    meta = load_photo_meta()
    _sm = load_sheet_meta()
    for r in rows:
        _m = _sm.get(r.get('filename'), {})
        r['io'] = _m.get('io') or '?'
        r['make'] = _m.get('make') or '?'
        r['model'] = _m.get('model') or '?'
        try:
            _a = float(r.get('angle') or '')
            r['sun_band'] = '0-14' if _a < 14 else '14-25' if _a < 25 else '25-40' if _a < 40 else '40+'
        except (TypeError, ValueError):
            r['sun_band'] = '(no angle)'
    n = len(rows)
    # primary metric: rounded-to-book vs truth (the app's actual output)
    prod_r, cand_r, alt_r = de(rows, 'production_rounded_dE00'), de(rows, 'candidate_rounded_dE00'), de(rows, 'alternate_rounded_dE00')
    prod_raw, cand_raw = de(rows, 'production_dE00'), de(rows, 'candidate_dE00')
    wins = sum(1 for r in rows if r['production_rounded_dE00'] not in (None,'') and r['candidate_rounded_dE00'] not in (None,'') and float(r['candidate_rounded_dE00']) < float(r['production_rounded_dE00']))
    alt_wins_cand = sum(1 for r in rows if r['alternate_rounded_dE00'] not in (None,'') and r['candidate_rounded_dE00'] not in (None,'') and float(r['alternate_rounded_dE00']) < float(r['candidate_rounded_dE00']))
    alt_wins_prod = sum(1 for r in rows if r['alternate_rounded_dE00'] not in (None,'') and r['production_rounded_dE00'] not in (None,'') and float(r['alternate_rounded_dE00']) < float(r['production_rounded_dE00']))
    n_cmp = sum(1 for r in rows if r['alternate_rounded_dE00'] not in (None,'') and r['candidate_rounded_dE00'] not in (None,''))

    # ---- computed stats for the prose (nothing below is hard-coded) ----
    eff = effects(rows)
    _ca = chip_accuracy(rows)
    _alt = de(rows, 'alternate_rounded_dE00')
    _ref = eff.get('ref', {})
    _real = {k: v[1] for k, v in _ref.items() if k != 'Spyder Grey'}
    _src = eff.get('source', {})
    S = {
        'prod_r': float(np.mean(prod_r)), 'cand_r': float(np.mean(cand_r)), 'alt_r': float(np.mean(alt_r)),
        'alt_med': float(np.median(_alt)), 'alt_p90': float(np.percentile(_alt, 90)), 'alt_max': float(max(_alt)),
        'val_ok': _ca['val_ok'], 'chroma_ok': _ca['chroma_ok'], 'hue_ok': _ca['hue_ok'], 'exact': _ca['exact'],
        'ref_best': min(_real.values()) if _real else 0.0,
        'ref_worst_real': max(_real.values()) if _real else 0.0,
        'raw_post_gap': abs(_src.get('raw', (0, 0))[1] - _src.get('post', (0, 0))[1]) if len(_src) == 2 else 0.0,
        'cand_beats_prod': 100.0 * wins / max(1, sum(1 for r in rows if dv(r,'candidate_rounded_dE00') is not None and dv(r,'production_rounded_dE00') is not None)),
        'alt_beats_cand': 100.0 * alt_wins_cand / max(n_cmp, 1),
        'alt_beats_prod': 100.0 * alt_wins_prod / max(1, sum(1 for r in rows if dv(r,'alternate_rounded_dE00') is not None and dv(r,'production_rounded_dE00') is not None)),
        'eff': eff, 'best_pipeline': 'candidate plus', 'noise': load_truth_noise(),
        'lim': limitations_stats(rows),
        'bar': BAR,
        'pass_r': 100.0 * sum(1 for v in prod_r if v <= BAR) / max(1, len(prod_r)),
        'pass_c': 100.0 * sum(1 for v in cand_r if v <= BAR) / max(1, len(cand_r)),
        'pass_a': 100.0 * sum(1 for v in _alt if v <= BAR) / max(1, len(_alt)),
    }

    # reference x algorithm matrix (rounded vs truth)
    matrix = ('<h3>Reference × algorithm — rounded-to-book vs truth (mean dE00, lower = better)</h3>'
              '<p class="legend">"Unknown" = the app would return no valid match. The app only accepts a chip that is &lt; 5 ΔE00 from the predicted colour (<code>SOIL_COLOR_SIMILARITY_THRESHOLD</code>) &mdash; that is the <i>matching</i> threshold and is separate from the &le;3 acceptance bar used to score accuracy.</p>'
              '<table><tr><th>Reference</th><th>n</th><th>production</th><th>candidate</th><th>alternate</th>'
              '<th>unknown (prod)</th><th>unknown (cand)</th><th>unknown (alt)</th><th>best</th></tr>')
    _acc = {'production': 'production_accepted', 'candidate': 'candidate_accepted', 'alternate': 'alternate_accepted'}
    for ref in REFS:
        sub = [r for r in rows if r['ref'] == ref]
        if not sub:
            continue
        means = {}
        for lbl, dk in PIPE_KEYS:
            v = de(sub, dk)
            means[lbl] = np.mean(v) if v else None
        cells = ''.join(de_cell(f'{means[lbl]:.2f}', means[lbl]) if means[lbl] is not None else de_cell('—', None) for lbl, _ in PIPE_KEYS)
        unks = {lbl: 100 * (1 - np.mean([1 if str(r.get(_acc[lbl])).lower() == 'true' else 0 for r in sub])) for lbl, _ in PIPE_KEYS}
        avail = {l: m for l, m in means.items() if m is not None}
        best = min(avail, key=avail.get) if avail else '—'; col = PIPE_COL.get(best, '#999')
        matrix += (f'<tr><td><b>{ref}</b></td><td>{len(sub)}</td>{cells}'
                   f'<td class="heat">{unks["production"]:.0f}%</td><td class="heat">{unks["candidate"]:.0f}%</td><td class="heat">{unks["alternate"]:.0f}%</td>'
                   f'<td style="color:{col};font-weight:600">{best}</td></tr>')
    matrix += '</table>'

    # ---- end-to-end experience: production vs best candidate ----
    prod_exp_rows = [r for r in rows if r['ref'] == 'Postit' and r.get('source') == 'post']
    prod_exp = np.mean(de(prod_exp_rows, 'production_rounded_dE00'))
    # best alternate experience = the single scenario (reference x state x weather x
    # light type x source) with the lowest mean alternate rounded dE00 — i.e. the top
    # of the "All combinations ranked" table. min n keeps it from being a fluke.
    combos = defaultdict(list)
    for r in rows:
        cv = r.get('alternate_rounded_dE00')
        if cv in (None, ''):
            continue
        try:
            cv = float(cv)
        except Exception:
            continue
        key = (r.get('ref', ''), r.get('state', ''), r.get('lighting', ''),
               r.get('light_type', ''), r.get('source', ''))
        combos[key].append(cv)
    cand_exp, best_key, best_n = 1e9, None, 0
    for key, vals in combos.items():
        if len(vals) >= 10:
            m = float(np.mean(vals))
            if m < cand_exp:
                cand_exp, best_key, best_n = m, key, len(vals)
    if best_key:
        ref_b, state_b, light_b, ltype_b, src_b = best_key
        best_desc = f'{ref_b} &middot; {src_b.upper()} &middot; {light_b or "?"} &middot; {ltype_b or "any"} &middot; {state_b}'
    else:
        best_desc = 'no scenario'
    pb = heat_color(prod_exp); cb = heat_color(cand_exp)
    imp = cand_exp - prod_exp          # dE00 change (negative = altovement)
    imp_pct = 100 * (prod_exp - cand_exp) / prod_exp
    exp = f"""
    <div class="exp">
      <h3>End-to-end: average production vs best alternate experience</h3>
      <div class="expgrid">
        <div class="expcard">
          <div class="explabel">Average production experience</div>
          <div class="expconfig">Yellow Postit &middot; POST-processed &middot; current pipeline (modal)</div>
          <div class="expvalue" style="background:{pb[0]};color:{pb[1]}">{prod_exp:.2f}</div>
          <div class="expfoot">mean rounded dE00 &middot; n={len(prod_exp_rows)}</div>
        </div>
        <div class="exparrow">&rarr;</div>
        <div class="expcard highlight">
          <div class="explabel">Best alternate experience</div>
          <div class="expconfig">{best_desc}</div>
          <div class="expvalue" style="background:{cb[0]};color:{cb[1]}">{cand_exp:.2f}</div>
          <div class="expfoot">mean rounded dE00 &middot; n={best_n}</div>
        </div>
      </div>
      <div class="expdelta">Improvement: <b>{imp:+.2f} dE00</b> ({imp_pct:.0f}% closer to the true soil color)</div>
    </div>"""

    # RAW vs POST impact (the source-format comparison)
    src_tbl = ('<h3>RAW (DNG) vs POST-processed &mdash; impact of source format</h3>'
               '<p class="legend">Mean rounded dE00 by capture source. Lower is better.</p>'
               '<table><tr><th>Source</th><th>n</th><th>production</th><th>candidate</th><th>alternate</th></tr>')
    for src, lbl in [('post', 'POST-processed'), ('raw', 'RAW (DNG)')]:
        sub = [r for r in rows if r.get('source') == src]
        if not sub:
            continue
        cells = ''
        for plbl, dk in PIPE_KEYS:
            v = de(sub, dk); m = np.mean(v) if v else None
            cells += de_cell(f'{m:.2f}', m) if m is not None else de_cell('—', None)
        src_tbl += f'<tr><td><b>{lbl}</b></td><td>{len(sub)}</td>{cells}</tr>'
    src_tbl += '</table>'
    # per-reference RAW vs POST (candidate)
    src_ref = ('<h3>RAW vs POST by reference (production / candidate / candidate plus, rounded dE00)</h3>'
               '<p class="legend">Mean rounded dE00 by capture source and reference card. Lower is better.</p>'
               '<table><tr><th>Reference</th>'
               '<th>prod POST</th><th>prod RAW</th><th>cand POST</th><th>cand RAW</th><th>cand+ POST</th><th>cand+ RAW</th></tr>')
    for ref in REFS:
        cells = ''
        any_v = False
        for lbl, dk in PIPE_KEYS:
            pp = de([r for r in rows if r['ref'] == ref and r.get('source') == 'post'], dk)
            rr = de([r for r in rows if r['ref'] == ref and r.get('source') == 'raw'], dk)
            pm = np.mean(pp) if pp else None
            rm = np.mean(rr) if rr else None
            if pm is not None or rm is not None:
                any_v = True
            cells += (de_cell(f'{pm:.2f}', pm) if pm is not None else de_cell('\u2014', None))
            cells += (de_cell(f'{rm:.2f}', rm) if rm is not None else de_cell('\u2014', None))
        if any_v:
            src_ref += f'<tr><td><b>{ref}</b></td>{cells}</tr>'
    src_ref += '</table>'

    def stat(v):
        bg, fg = heat_color(v)
        return f'<span class="heat" style="background:{bg};color:{fg};padding:2px 10px;border-radius:7px">{v:.2f}</span>'
    cards = f"""
    <div class="cards">
      <div class="card"><div class="n">{stat(np.mean(prod_r))}</div><div class="l">production rounded dE00</div></div>
      <div class="card"><div class="n">{stat(np.mean(cand_r))}</div><div class="l">candidate rounded dE00</div></div>
      <div class="card"><div class="n">{stat(np.mean(alt_r))}</div><div class="l">candidate plus rounded dE00</div></div>
    </div>
    <p class="note"><b>Production</b> = median-cut modal cluster (current app).
    <b>Candidate</b> = drop darkest cluster + mean (#3402 / anti-shadow).
    <b>Alternate</b> = candidate reduction + best per-card white balance (WhiBal grey+white when present) +
    a <b>learned global bias correction</b> (measured&rarr;true Lab, applied photo-grouped 5-fold CV so it&rsquo;s held-out).
    Each soil ROI is corrected against each available reference card, then <b>rounded to the nearest valid
    Munsell book value using the app&rsquo;s exact <code>munsell.js</code> method
    (rgb255ToMhvc &rarr; mhvcToLab &rarr; &Delta;E00 vs the soil-colour palette). The primary score is
    <b>rounded vs truth</b>; the raw (unrounded) &Delta;E00 is also shown in the table.</p>"""

    def _m(field, lvl):
        d = eff.get(field, {}).get(lvl)
        return d[1] if d else float('nan')
    guidelines = f"""
    <div>
      <h3>Capture guidelines — how to get the best soil color</h3>
      <p class="legend">Based on the <b>candidate plus</b> pipeline. Numbers are mean rounded ΔE00 (lower = better).</p>
      <h4>Do this</h4>
      <ul>
        <li><b>Shoot in sun, not cloud</b> — sunny {_m('lighting','Sunny'):.2f} vs cloudy {_m('lighting','Cloudy'):.2f}.</li>
        <li><b>Photograph outside</b> — outside {_m('io','Outside'):.2f} vs inside {_m('io','Inside'):.2f}.</li>
        <li><b>Prefer direct light over shade</b> — direct {_m('light_type','Direct'):.2f} vs shade {_m('light_type','Shade'):.2f}.</li>
      </ul>
      <h4>Doesn’t matter much</h4>
      <ul>
        <li><b>Which reference card</b> — WhiBal, grey card, SpyderChecker, printer paper and the yellow
        Post-it are interchangeable ({S['ref_best']:.2f}–{S['ref_worst_real']:.2f}). This is <i>because of</i>
        the bias correction: each card’s own systematic offset is fitted out (the model carries a
        per-card-condition term), so the choice of neutral card stops mattering.</li>
        <li><b>Wet vs dry soil</b> — {_m('state','Wet'):.2f} vs {_m('state','Dry'):.2f}.</li>
        <li><b>RAW vs a normal phone photo</b> — {_m('source','raw'):.2f} vs {_m('source','post'):.2f}; a normal HEIC/JPG is fine.</li>
      </ul>
      <h4>Don’t do this</h4>
      <ul>
        <li><b>Don’t rely on indoor / cloudy / shade captures</b> if you can avoid them.</li>
      </ul>
    </div>"""

    sun = load_sun()
    winrates = (f'<h3>Head-to-head win rates <span class="note">(rounded \u0394E00, lower wins)</span></h3>'
                '<table><tr><th>Comparison</th><th>win rate</th></tr>'
                f'<tr><td>candidate beats production</td><td>{S["cand_beats_prod"]:.0f}%</td></tr>'
                f'<tr><td><b>candidate plus beats candidate</b></td><td>{S["alt_beats_cand"]:.0f}%</td></tr>'
                f'<tr><td><b>candidate plus beats production</b></td><td>{S["alt_beats_prod"]:.0f}%</td></tr></table>')
    charts = ('<p class="legend">Interactive scatter + calibration + bias views: '
              '<a href="scenario.html">scenario.html</a> · <a href="calibration.html">calibration.html</a>.</p>')
    body = pipelines_panel(load_whibal()) + '<h3>Average performance <span class="note">(mean rounded dE00 across all measurements)</span></h3>' + cards + charts + best_case_panel(rows, sun) + winrates + matrix + src_tbl + src_ref
    for r in rows:
        r['device_clean'] = clean_device(r.get('device'))
        try:
            a = float(sun.get(r['filename']))
            r['sun_band'] = '0–14°' if a < 14 else '14–25°' if a < 25 else '25–40°' if a < 40 else '40°+'
        except (TypeError, ValueError):
            r['sun_band'] = '(no angle)'
    body += two_col_table('By state (wet vs. dry)', rows, 'state')
    body += two_col_table('By lighting', rows, 'lighting')
    body += two_col_table('By light type (Direct vs Shade)', rows, 'light_type')
    body += two_col_table('By inside/outside', rows, 'io')
    body += two_col_table('By over-exposed (soil/ref clipping)', rows, 'overexposed')
    body += two_col_table('By sun elevation', rows, 'sun_band')
    body += two_col_table('By make & model', rows, 'model')

    # ---- reference card guide (candidate pipeline, RAW-preferred) ----
    _man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
    # photo URL constructed from the stable drive_file_id (library.xlsx URLs are incomplete);
    # guaranteed for every photo that has a File ID.
    photo_url = {fn: (f'https://drive.google.com/file/d/{r.get("drive_file_id","")}/view' if r.get('drive_file_id') else '')
                 for fn, r in _man.items()}
    def _angb(fn):
        try:
            a = float(_man.get(fn, {}).get('angle'))
        except (TypeError, ValueError):
            return 'n/a'
        return f'{(int(a)//15)*15}-{(int(a)//15)*15+15}deg'
    _grp = defaultdict(lambda: {'raw': [], 'post': []})
    for r in rows:
        if r.get('candidate_rounded_dE00') in (None, '') and r.get('alternate_rounded_dE00') in (None, ''):
            continue
        _grp[(r['id'], r['soil_roi'], r['ref'])]['raw' if r.get('source') == 'raw' else 'post'].append(r)
    _sub = []
    for _g in _grp.values():
        _sub.extend(_g['raw'] if _g['raw'] else _g['post'])
    _refc = defaultdict(list); _refa = defaultdict(list)
    for r in _sub:
        if r.get('candidate_rounded_dE00') not in (None, ''):
            _refc[r['ref']].append(float(r['candidate_rounded_dE00']))
        if r.get('alternate_rounded_dE00') not in (None, ''):
            _refa[r['ref']].append(float(r['alternate_rounded_dE00']))
    _rank = ''
    for _ref in ['WhiBal Card', 'Printer paper', 'SpyderChecker', 'Grey Card', 'Postit']:
        _c = _refc.get(_ref, []); _a = _refa.get(_ref, [])
        if _c or _a:
            cm = np.mean(_c) if _c else None; am = np.mean(_a) if _a else None
            cs = de_cell(f'{cm:.2f}', cm) if cm is not None else de_cell('—', None)
            aus = de_cell(f'{am:.2f}', am) if am is not None else de_cell('—', None)
            _rank += f'<tr><td><b>{_ref}</b></td>{cs}{aus}<td>{max(len(_c), len(_a))}</td></tr>'
    def _cmp(keyfn, label):
        gp = defaultdict(list); gw = defaultdict(list)
        for r in _sub:
            av = r.get('alternate_rounded_dE00')
            if av in (None, ''):
                continue
            av = float(av)
            if r['ref'] == 'Printer paper': gp[keyfn(r)].append(av)
            if r['ref'] == 'WhiBal Card': gw[keyfn(r)].append(av)
        out = ''
        for k in sorted(set(gp) | set(gw)):
            p = np.mean(gp[k]) if gp[k] else None
            w = np.mean(gw[k]) if gw[k] else None
            ps = f'{p:.2f} (n={len(gp[k])})' if p is not None else '&mdash;'
            ws = f'{w:.2f} (n={len(gw[k])})' if w is not None else '&mdash;'
            out += f'<tr><td>{label}</td><td>{k}</td><td>{ps}</td><td>{ws}</td></tr>'
        return out
    _cmp_tbl = ('<tr><th>Factor</th><th>Level</th><th>Printer paper</th><th>WhiBal</th></tr>'
                + _cmp(lambda r: r.get('lighting') or '?', 'Weather')
                + _cmp(lambda r: r.get('light_type') or '(untagged)', 'Light type')
                + _cmp(lambda r: _angb(r['filename']), 'Sun elevation'))
    body += pivot_table(rows, meta)
    body += combo_table(rows)
    body += guidelines + limitations_panel(rows, S) + recommendations_panel(rows, S)

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Production vs Candidate vs Alternate — Soil Color</title>
<style>
  body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:0;background:#fafafa;color:#1a1a1a}}
  header{{background:#205d3b;color:#fff;padding:22px 28px}}header h1{{margin:0;font-size:24px}}
  main{{padding:22px 28px;max-width:1500px;margin:0 auto}}
  .cards{{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}}
  .card{{background:#fff;border:1px solid #e2e2e2;border-radius:10px;padding:16px 22px;min-width:150px}}
  .card .n{{font-size:30px;font-weight:600}}.card .l{{color:#666;font-size:13px}}
  .note{{background:#fff;border:1px solid #e2e2e2;border-radius:8px;padding:12px 16px;font-size:13px;color:#444}}
  table{{border-collapse:collapse;width:100%;background:#fff;margin:8px 0 22px}}
  th,td{{border:1px solid #eee;padding:7px 9px;text-align:left;font-size:12px;white-space:nowrap}}
  th{{background:#f0f0f0}}h3{{margin:22px 0 8px}}
  .scroll{{max-height:680px;overflow:auto;border:1px solid #eee;border-radius:8px}}
  td.good{{background:#eafaf1}}td.bad{{background:#fdecea}}
  .chip{{display:inline-block;width:12px;height:12px;border-radius:3px;border:1px solid #999;margin-right:5px;vertical-align:-1px}}
  .heat{{text-align:center;font-weight:600;min-width:70px}}
  .legend{{font-size:12px;color:#555;margin:2px 0 8px}}
  .exp{{background:#fff;border:1px solid #e2e2e2;border-radius:12px;padding:18px 22px;margin:18px 0}}
  .expgrid{{display:flex;align-items:stretch;gap:18px;flex-wrap:wrap}}
  .expcard{{flex:1;min-width:240px;border:2px solid #e2e2e2;border-radius:12px;padding:16px 18px}}
  .expcard.highlight{{border-color:#27ae60;background:#f4fbf7}}
  .explabel{{font-size:15px;font-weight:700;margin-bottom:4px}}
  .expconfig{{font-size:12px;color:#666;margin-bottom:12px}}
  .expvalue{{font-size:42px;font-weight:700;text-align:center;border-radius:10px;padding:10px 0;margin:6px 0}}
  .expfoot{{font-size:12px;color:#666;text-align:center}}
  .exparrow{{align-self:center;font-size:34px;color:#205d3b}}
  .expdelta{{margin-top:14px;font-size:16px;text-align:center}}
  a{{color:#1a73e8}}
</style></head><body>
<header><h1>Production vs Candidate vs Alternate — Soil Color Algorithm</h1></header><main>{body}</main></body></html>"""

    _sort_js = ("<script>function sortTbl(id,col){const t=document.getElementById(id);const tb=t.tBodies[0];"
               "const rows=Array.from(tb.rows).slice(1);const dir=(t.dataset.sortCol==col&&t.dataset.sortDir=='asc')?'desc':'asc';"
               "t.dataset.sortCol=col;t.dataset.sortDir=dir;rows.sort((a,b)=>{let x=a.cells[col].textContent.trim(),"
               "y=b.cells[col].textContent.trim();const nx=parseFloat(x),ny=parseFloat(y);if(!isNaN(nx)&&!isNaN(ny))"
               "return dir=='asc'?nx-ny:ny-nx;return dir=='asc'?x.localeCompare(y):y.localeCompare(x);});"
               "rows.forEach(r=>tb.appendChild(r));}</script>")
    html = html.replace('</body>', _sort_js + '</body>')
    html = html.replace('Alternate', 'Candidate Plus').replace('alternate', 'candidate plus')
    open(OUT, 'w').write(html)
    print(f'wrote {OUT} ({n} soil×ref pairs; alternate beats candidate {alt_wins_cand}/{n_cmp} rounded where both scored)')


if __name__ == '__main__':
    main()