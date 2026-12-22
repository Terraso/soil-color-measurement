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
Generate scenario.html — a "build your own scenario" tool. Embeds the results and
lets the user filter by weather, light type, soil state, reference, device, source,
sun-elevation bucket and sample. Shows average rounded dE00 + n for the filtered set,
plus a filterable "Measured vs Actual" calibration scatter and the "Bias Correction -
Candidate Plus" curves. Read-only w.r.t. data.
"""
import csv
import io, json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def rr(x):
    return round(x, 3) if x is not None else None

def f(v):
    try:
        return float(v)
    except Exception:
        return None

# ---- Munsell notation -> (hue 0-100, value, chroma) ----
HUE_FAMS = ['R', 'YR', 'Y', 'GY', 'G', 'BG', 'B', 'PB', 'P', 'RP']
def parse_mun(s):
    s = (s or '').strip()
    if not s: return None
    if s[:1] in ('N', 'n'):
        m = re.match(r'^N\s*([\d.]+)', s)
        return (None, float(m.group(1)), 0.0) if m else None
    m = re.match(r'^([\d.]+)(YR|GY|BG|PB|RP|R|Y|G|B|P)\s+([\d.]+)\s*/\s*([\d.]+)', s, re.I)
    if not m: return None
    num = float(m.group(1)); fam = m.group(2).upper()
    fi = HUE_FAMS.index(fam) if fam in HUE_FAMS else 0
    return (fi * 10.0 + num, float(m.group(3)), float(m.group(4)))

def unwrap(meas, true, span=100.0):
    return true + ((meas - true + span / 2) % span - span / 2)

rows = list(csv.DictReader(open(os.path.join(OUT, 'results.csv'))))
rows = [r for r in rows if '(cal)' not in (r.get('ref') or '')]   # drop the grey-card 150 'cal' experiment
man_ang = {r['filename']: r.get('angle', '') for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
SHEET_CSV = 'https://docs.google.com/spreadsheets/d/1ZPWkFrfZXwJEfxddM2SUPlkckDcdFlTB3LLVNSjiJ6g/export?format=csv&gid=1231510876'
def _sheet_io():
    import urllib.request
    txt = urllib.request.urlopen(SHEET_CSV, timeout=30).read().decode('utf-8')
    rr = list(csv.reader(io.StringIO(txt))); h = rr[0]
    fi = h.index('filename') if 'filename' in h else None
    ii = h.index('Inside/Outside') if 'Inside/Outside' in h else None
    return {(r[fi] or '').strip(): (r[ii] or '').strip() for r in rr[1:] if fi is not None and (r[fi] or '').strip()}
sheet_io = _sheet_io()

# results.csv stores the truth only as a ROUNDED book chip. The spectrometer's raw
# L*a*b* is the unrounded ("measured") truth, so we read it from the sheet and convert
# once -- giving the X axis both forms, same as the Y axis has.
_sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from run_eval import lab_to_munsell, load_spectro_lab, munsell_to_lab, rgb_to_lab  # noqa: E402
_spectro = load_spectro_lab()

# The same measurements in L*a*b*. Two truth forms (the instrument's unrounded Lab,
# and the Lab of the rounded book chip) and two pipeline forms (the raw computed Lab,
# and the Lab of the chip it snapped to) -- so the L*a*b* view is the Munsell view's
# exact counterpart and the Measured/Rounded toggle means the same thing in both.
def _lab3(v):
    if v is None:
        return None
    try:
        return [round(float(x), 2) for x in v]
    except Exception:
        return None

def _lab_of_rgb(s):
    if not s:
        return None
    try:
        p = [float(x) for x in str(s).replace(' ', '').split(',') if x != '']
        return _lab3(rgb_to_lab(p))
    except Exception:
        return None

def _lab_of_spec(spec):
    spec = (spec or '').strip()
    if not spec or spec.upper() == 'N/A':      # 'N/A' is a blank, not a notation
        return None
    try:
        return _lab3(munsell_to_lab(spec))
    except Exception:
        return None

def truth_measured(id_, state, fallback):
    lab = (_spectro.get((id_, state or ''), {}) or {}).get('lab')
    if lab is None:
        return fallback                      # no instrument reading -> chip is all we have
    try:
        return lab_to_munsell(lab)
    except Exception:
        return fallback
data = []
comp_lo = {'value': [1e9, -1e9], 'chroma': [1e9, -1e9], 'hue': [1e9, -1e9]}
COMP_ALL = {'value': [], 'chroma': [], 'hue': []}
TRUTH_LOHI = {'value': [1e9, -1e9], 'chroma': [1e9, -1e9], 'hue': [1e9, -1e9]}
def note_range(comp, v, truth=False):
    if v is None: return
    COMP_ALL[comp].append(float(v))
    comp_lo[comp][0] = min(comp_lo[comp][0], v); comp_lo[comp][1] = max(comp_lo[comp][1], v)
    if truth:
        TRUTH_LOHI[comp][0] = min(TRUTH_LOHI[comp][0], v); TRUTH_LOHI[comp][1] = max(TRUTH_LOHI[comp][1], v)

for r in rows:
    prod = f(r.get('production_rounded_dE00'))
    cand = f(r.get('candidate_rounded_dE00'))
    if prod is None or cand is None:
        continue
    tp = parse_mun(r.get('truth_munsell'))
    if tp is None:
        continue
    th, tv, tc = tp          # hue, value, chroma
    def comps(mun, ref_hue=None):
        mp = parse_mun(mun)
        if mp is None: return None
        mh, mv, mc = mp
        rh = th if ref_hue is None else ref_hue
        if mh is not None and rh is not None: mh = unwrap(mh, rh)
        for comp, v in zip(('value', 'chroma', 'hue'), (mv, mc, mh)):
            note_range(comp, v)
        return [mv, mc, mh]
    tarr = [tv, tc, th]                                    # rounded truth (a book chip)
    tmun_meas = truth_measured(r.get('id'), r.get('state'), r.get('truth_munsell'))
    tp2 = parse_mun(tmun_meas)
    tarr_meas = [tv, tc, th] if tp2 is None else [tp2[1], tp2[2], tp2[0]]   # measured truth
    th_meas = tarr_meas[2]
    for comp, v in zip(('value', 'chroma', 'hue'), tarr):
        note_range(comp, v, truth=True)
    for comp, v in zip(('value', 'chroma', 'hue'), tarr_meas):
        note_range(comp, v, truth=True)
    parr = comps(r.get('production_munsell'))
    carr = comps(r.get('candidate_munsell'))
    aarr = comps(r.get('alternate_munsell'))
    # the same three pipelines, but snapped to the nearest book chip (what the app shows)
    pvarr = comps(r.get('production_valid'), th)
    cvarr = comps(r.get('candidate_valid'), th)
    avarr = comps(r.get('alternate_valid'), th)
    # raw predictions compared against the unrounded truth
    parr = comps(r.get('production_munsell'), th_meas)
    carr = comps(r.get('candidate_munsell'), th_meas)
    aarr = comps(r.get('alternate_munsell'), th_meas)
    alt = f(r.get('alternate_rounded_dE00'))
    ang = f(r.get('angle')) or f(man_ang.get(r.get('filename'), ''))
    bucket = 'n/a' if ang is None else f'{(max(0, min(89, int(ang))) // 15) * 15}-{(max(0, min(89, int(ang))) // 15) * 15 + 15}'
    # --- the same comparison expressed in L*a*b* ---
    _sp_lab = (_spectro.get((r.get('id'), r.get('state') or ''), {}) or {}).get('lab')
    tlab_meas = _lab3(_sp_lab) or _lab_of_spec(r.get('truth_munsell'))
    tlab_book = _lab_of_spec(r.get('truth_munsell_book') or r.get('truth_munsell'))
    data.append({
        'id': r.get('id', ''), 'src': (r.get('source') or '?').upper(),
        'soil': r.get('state') or r.get('soil_roi') or '?', 'ref': r.get('ref', ''),
        'light': r.get('lighting') or '?', 'ltype': r.get('light_type') or '?',
        'io': sheet_io.get(r.get('filename'), '') or '?', 'dev': r.get('device') or '?', 'ang': bucket,
        'prod': round(prod, 3), 'cand': round(cand, 3),
        'alt': round(alt, 3) if alt is not None else None,
        'sprod': rr(f(r.get('production_rounded_dE00_spectro'))), 'scand': rr(f(r.get('candidate_rounded_dE00_spectro'))), 'salt': rr(f(r.get('alternate_rounded_dE00_spectro'))),
        'bprod': rr(f(r.get('production_rounded_dE00_book'))), 'bcand': rr(f(r.get('candidate_rounded_dE00_book'))), 'balt': rr(f(r.get('alternate_rounded_dE00_book'))),
        't': tarr, 'tmeas': tarr_meas,
        'tmun_meas': tmun_meas,
        'p': parr, 'c': carr, 'a': aarr,
        'pv': pvarr, 'cv': cvarr, 'av': avarr,
        'tmun': r.get('truth_munsell'), 'pmun': r.get('production_munsell'),
        'cmun': r.get('candidate_munsell'), 'amun': r.get('alternate_munsell'),
        # L*a*b* counterparts: tl/tb = unrounded/rounded truth,
        # pl/cl/al = raw computed Lab, pvl/cvl/avl = Lab of the snapped chip
        'tl': tlab_meas, 'tb': tlab_book,
        'pl': _lab_of_rgb(r.get('production_rgb')), 'cl': _lab_of_rgb(r.get('candidate_rgb')), 'al': _lab_of_rgb(r.get('alternate_rgb')),
        'pvl': _lab_of_spec(r.get('production_valid')), 'cvl': _lab_of_spec(r.get('candidate_valid')), 'avl': _lab_of_spec(r.get('alternate_valid')),
    })

CATS = [('light', 'Weather'), ('ltype', 'Light type'), ('io', 'Inside/Outside'),
        ('soil', 'Soil state'), ('ref', 'Reference'), ('src', 'Source (RAW/POST)'),
        ('ang', 'Sun elevation'), ('dev', 'Device'), ('id', 'Sample')]
opts = {}
for k, _ in CATS:
    opts[k] = sorted({d[k] for d in data})

# stable axis ranges for the scatter (from all rows) so slicing doesn't jump the axes
def padrange(lo, hi):
    if lo > hi: return [0, 1]
    if hi == lo: hi = lo + 1
    p = (hi - lo) * 0.05
    return [lo - p, hi + p]
def datarange(comp):
    """Axis range = the full span of the data. Nothing is ever clipped, however far
    out a point sits; a zoomed-out axis is preferred to a hidden point."""
    return comp_lo[comp][0], comp_lo[comp][1]
SCALER = {k: padrange(*datarange(k)) for k in comp_lo}

# ---- bias-correction curves (global; from the fitted map) ----
def svg_line(pts, color, w=2.0, dash=''):
    d = 'M ' + ' L '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{" stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""}/>'

def correction_panel(title, data, xlab, ylab, W=360, H=340):
    if not data: return ''
    ml, mr, mt, mb = 52, 12, 28, 44
    pw, ph = W-ml-mr, H-mt-mb
    xs = [x for x, _ in data]; ys = [y for _, y in data]
    xlo, xhi = min(0.0, min(xs)), max(xs); xhi += (xhi-xlo)*0.05 or 1.0
    ym = (max(abs(min(ys)), abs(max(ys))) * 1.1) or 1.0
    def X(v): return ml + (v-xlo)/(xhi-xlo)*pw
    def Y(v): return mt + (ym-v)/(2*ym)*ph
    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    s.append(f'<text x="{ml+pw/2}" y="18" font-size="12" text-anchor="middle" fill="#111">{title}</text>')
    for t in np.linspace(xlo, xhi, 4):
        s.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt+ph}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{X(t):.1f}" y="{mt+ph+14}" font-size="9" text-anchor="middle" fill="#666">{t:.0f}</text>')
    for t in np.linspace(-ym, ym, 4):
        s.append(f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{ml+pw}" y2="{Y(t):.1f}" stroke="#f0f0f0"/>')
        s.append(f'<text x="{ml-6}" y="{Y(t)+3:.1f}" font-size="9" text-anchor="end" fill="#666">{t:+.0f}</text>')
    s.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#333"/>')
    s.append(f'<line x1="{ml}" y1="{Y(0):.1f}" x2="{ml+pw}" y2="{Y(0):.1f}" stroke="#888" stroke-width="1.2"/>')
    for x, y in data:
        s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2" fill="#555" fill-opacity="0.3"/>')
    if len(data) >= 3:
        c2 = np.polyfit(xs, ys, 2)
        s.append(svg_line([(X(x), Y(c2[0]*x*x + c2[1]*x + c2[2])) for x in np.linspace(xlo, xhi, 50)], '#c0392b', 2.3))
    if len(data) >= 2:
        c1 = np.polyfit(xs, ys, 1)
        s.append(svg_line([(X(xlo), Y(c1[0]*xlo+c1[1])), (X(xhi), Y(c1[0]*xhi+c1[1]))], '#2980b9', 1.8, '5 4'))
    s.append(f'<text x="{ml+pw/2}" y="{H-8}" font-size="10" text-anchor="middle" fill="#111">{xlab}</text>')
    s.append(f'<text x="12" y="{mt+ph/2}" font-size="10" text-anchor="middle" fill="#111" transform="rotate(-90, 12, {mt+ph/2:.1f})">{ylab}</text>')
    s.append('</svg>')
    return '\n'.join(s)

corr = {'value': [], 'chroma': [], 'hue': []}
_bpath = os.path.join(OUT, 'bias_model.json')
if os.path.exists(_bpath):
    for ml, tl, _s, _sr, _rf in json.load(open(_bpath)).get('pairs', []):
        ml = np.array(ml, float); tl = np.array(tl, float)
        corr['value'].append((ml[0]/10.0, (tl[0]-ml[0])/10.0))
        mc = math.hypot(ml[1], ml[2]); tc2 = math.hypot(tl[1], tl[2])
        corr['chroma'].append((mc, tc2-mc))
        mh = math.degrees(math.atan2(ml[2], ml[1])) % 360; th2 = math.degrees(math.atan2(tl[2], tl[1])) % 360
        corr['hue'].append((mh, (th2-mh+180) % 360-180))
corr_svg = (correction_panel('Hue correction', corr['hue'], 'measured hue (°)', 'Δ h°')
            + correction_panel('Value correction', corr['value'], 'measured value', 'Δ (true−measured)')
            + correction_panel('Chroma correction', corr['chroma'], 'measured chroma', 'Δ C*'))

html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Build your own scenario</title><style>
body{font-family:-apple-system,Arial;margin:0;background:#f4f4f4;color:#1a1a1a}
header{background:#205d3b;color:#fff;padding:16px 22px}
main{display:flex;gap:0;height:calc(100vh - 70px)}
.tbtn{margin:0 4px 0 0;padding:5px 10px;border:1px solid #ccc;border-radius:5px;background:#fff;cursor:pointer;font-size:12px}
.tbtn.on{background:#2c6e9b;color:#fff;border-color:#2c6e9b}
#filters{width:290px;overflow-y:auto;background:#fff;border-right:1px solid #ddd;padding:14px}
.cat{margin-bottom:14px;border-bottom:1px solid #eee;padding-bottom:10px}
.cat h3{margin:0 0 6px;font-size:13px}
.cat .opts{max-height:150px;overflow-y:auto}
.cat label{display:block;font-size:12px;padding:1px 0}
.cat .all{font-size:11px;color:#205d3b;cursor:pointer;text-decoration:underline}
.hist{display:flex;gap:8px;align-items:flex-end;margin-top:8px;flex-wrap:wrap}
.hbar{cursor:pointer;text-align:center}
.hcol{width:26px;background:#c8d8cf;border-radius:3px 3px 0 0;border:2px solid transparent}
.hcol.on{background:#205d3b}
.hbar:hover .hcol{border-color:#205d3b}
.hlbl{font-size:10px;color:#555;margin-top:3px}
.hn{font-size:10px;color:#999}
#result{flex:1;padding:22px;overflow-y:auto}
.cards{display:flex;gap:14px;flex-wrap:wrap}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:18px 22px;min-width:150px}
.card .big{font-size:30px;font-weight:700}
.card .lbl{font-size:12px;color:#666}
.good{color:#205d3b}.bad{color:#c0392b}
.bar{margin-top:20px}
table{border-collapse:collapse;background:#fff;width:100%}
th,td{border:1px solid #ddd;padding:5px 9px;font-size:12px;text-align:left}
th{background:#f0f0f0}
h2{margin:26px 0 8px;font-size:18px;color:#205d3b}
.note{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;font-size:12px;color:#444;margin:8px 0}
.scatter-wrap{display:flex;gap:12px;flex-wrap:nowrap;align-items:flex-start;background:#fff;border:1px solid #ddd;border-radius:10px;padding:12px}
.scatter-wrap > div{flex:1 1 0;min-width:0}
.scatter-wrap canvas{border:1px solid #eee;width:100%;height:auto}
.scatter-wrap svg{flex:1 1 0;min-width:0;width:100%;height:auto;display:block}
.sw{display:inline-block;width:11px;height:11px;margin-right:6px;vertical-align:middle;border:1px solid #ccc;border-radius:2px}
.zoombtns{float:right}
.zoombtns button{width:20px;height:20px;margin-left:3px;border:1px solid #bbb;border-radius:4px;background:#fff;cursor:pointer;font-size:13px;line-height:1;font-weight:700}
.zoombtns button:hover{background:#eef4ef}
.zoomlbl{font-size:10px;color:#666;text-align:center;margin-top:2px}
#tip{position:fixed;display:none;background:#222;color:#fff;padding:6px 9px;border-radius:6px;font-size:12px;pointer-events:none;z-index:99;white-space:nowrap}
</style></head><body>
<header><h2 style="margin:0">Build your own scenario</h2>
<div style="font-size:12px;opacity:.9">Filter by any combination below; all start selected. Shows average rounded dE00 (lower = better) and n, plus a filterable Measured-vs-Actual calibration.</div></header>
<main>
<div id="filters"></div>
<div id="result">
  <div class="cards" id="cards"></div>
  <div class="bar" id="breakdown"></div>

  <h2>Measured vs Actual</h2>
  <div class="note">Each point is one measurement in the current filter. <b>X</b> = the true value; <b>Y</b> = the pipeline’s computed value. The dotted <b>truth line</b> (1:1) is perfect — points on it are exactly right. Candidate plus hugs it; production/candidate scatter off it. Hover a point for its colours. Use <b>Pipeline</b> in the left menu to show/hide each pipeline.
    <div style="margin-top:8px"><span style="font-size:12px;opacity:.8">Show on both axes:</span>
      <button class="tbtn" id="mode_meas">Measured</button>
      <button class="tbtn" id="mode_round">Rounded</button>
      <span style="font-size:12px;opacity:.8;margin-left:14px">Colour space:</span>
      <button class="tbtn" id="space_mun">Munsell</button>
      <button class="tbtn" id="space_lab">L*a*b*</button>
      <span style="font-size:11px;opacity:.7;margin-left:6px" id="modeNote"></span></div>
  </div>
  <div class="scatter-wrap">
    <div><div style="font-size:12px;font-weight:600;text-align:center"><span id="ttl0">Munsell hue</span>
        <span class="zoombtns" id="zoomwrap"><button id="hueIn" title="zoom in">+</button><button id="hueOut" title="zoom out">&minus;</button></span>
      </div><canvas id="sc_0" width="360" height="340"></canvas>
      <div class="zoomlbl" id="hueZoomLbl"></div></div>
    <div><div style="font-size:12px;font-weight:600;text-align:center"><span id="ttl1">Munsell value</span></div><canvas id="sc_1" width="360" height="340"></canvas></div>
    <div><div style="font-size:12px;font-weight:600;text-align:center"><span id="ttl2">Munsell chroma</span></div><canvas id="sc_2" width="360" height="340"></canvas></div>
  </div>

  <h2>Bias Correction - Candidate Plus</h2>
  <div class="note">The learned non-linear correction (global — not affected by the filters). Red = quadratic fit (bends = non-linear); blue dashed = straight linear fit for contrast; grey 0-line = no correction.</div>
  <div class="scatter-wrap">__CORR_SVG__</div>
</div>
</main>
<div id="tip"></div>
<script>
const DATA = __DATA__;
const CATS = __CATS__;
const OPTS = __OPTS__;
const SCALER = __SCALER__;
const state = {};
for (const [k] of CATS) state[k] = new Set(OPTS[k]);
const pipeShow = {'production': true, 'candidate': true, 'candidate plus': true};
// [label, measured-Munsell key, colour, munsell-string key, rounded-Munsell key,
//  measured-Lab key, rounded-Lab key]
const PIPES = [['production','p','#e74c3c','pmun','pv','pl','pvl'],
               ['candidate','c','#3498db','cmun','cv','cl','cvl'],
               ['candidate plus','a','#27ae60','amun','av','al','avl']];
let valueMode = 'measured';      // 'measured' = raw computed value, 'rounded' = snapped book chip
// Which set of three aspects the panels show. The two spaces are the same
// measurement described twice: Munsell components, or the L*a*b* the pipelines
// actually compute in. Both are Measured-vs-Actual plots against the same truth.
const SPACES = {
  munsell: {
    name: 'Munsell',
    // panel order matches the canvases left to right
    panels: [{ ci: 2, label: 'Munsell hue', zoom: true }, { ci: 0, label: 'Munsell value' }, { ci: 1, label: 'Munsell chroma' }],
    truth: { rounded: 't', measured: 'tmeas' },   // rounded = book chip, measured = instrument
    meas: 1, round: 4,                            // PIPES indices
    note: {
      measured: 'the algorithm\u2019s raw computed value, before snapping to a book chip',
      rounded: 'the nearest book chip after snapping \u2014 what the app shows the user',
    },
  },
  lab: {
    name: 'L*a*b*',
    panels: [{ ci: 0, label: 'L*' }, { ci: 1, label: 'a*' }, { ci: 2, label: 'b*' }],
    truth: { rounded: 'tb', measured: 'tl' },     // rounded = book chip's Lab, measured = instrument Lab
    meas: 5, round: 6,
    note: {
      measured: 'the pipeline\u2019s raw L*a*b*, measured against the spectrometer\u2019s own reading',
      rounded: 'the L*a*b* of the book chip each one snapped to \u2014 what the app shows the user',
    },
  },
};
let spaceMode = 'munsell';
// Hue zoom is independent of the Measured/Rounded mode: swapping modes must not
// move the view, or the two cannot be compared side by side.
let hueZoom = { lo: 7, hi: 25 };
function setHueZoom(lo, hi) {
  if (hi <= lo) return;
  hueZoom = { lo, hi };
  const l = document.getElementById('hueZoomLbl');
  if (l) l.textContent = 'hue ' + lo.toFixed(1) + ' to ' + hi.toFixed(1);
  renderScatter();
}
function zoomHue(dir) {
  const c = (hueZoom.lo + hueZoom.hi) / 2;
  const half = (hueZoom.hi - hueZoom.lo) / 2 * (dir > 0 ? 0.8 : 1.25);
  setHueZoom(Math.round((c - half) * 10) / 10, Math.round((c + half) * 10) / 10);
}
function updateModeNote() {
  document.getElementById('modeNote').textContent = SPACES[spaceMode].note[valueMode];
}
function applyPanelLabels() {
  const sp = SPACES[spaceMode];
  sp.panels.forEach((p, i) => {
    const el = document.getElementById('ttl' + i);
    if (el) el.textContent = p.label;
  });
  // the zoom control is a Munsell-hue thing only; L*a*b* panels always fit their points
  const showZoom = sp.panels.some(p => p.zoom);
  const zw = document.getElementById('zoomwrap'), zl = document.getElementById('hueZoomLbl');
  if (zw) zw.style.display = showZoom ? '' : 'none';
  if (zl) zl.style.display = showZoom ? '' : 'none';
}
function setValueMode(m) {
  valueMode = m;
  document.getElementById('mode_meas').classList.toggle('on', m === 'measured');
  document.getElementById('mode_round').classList.toggle('on', m === 'rounded');
  updateModeNote();
  renderScatter();
}
function setSpace(s) {
  spaceMode = s;
  document.getElementById('space_mun').classList.toggle('on', s === 'munsell');
  document.getElementById('space_lab').classList.toggle('on', s === 'lab');
  applyPanelLabels();
  updateModeNote();
  renderScatter();   // the hue zoom is deliberately left alone across this swap too
}
document.getElementById('mode_meas').onclick = () => setValueMode('measured');
document.getElementById('mode_round').onclick = () => setValueMode('rounded');
document.getElementById('space_mun').onclick = () => setSpace('munsell');
document.getElementById('space_lab').onclick = () => setSpace('lab');
setSpace('munsell');   // sets the button state too, not just the labels

function buildFilters() {
  const el = document.getElementById('filters');
  el.innerHTML = '';
  // Pipeline show/hide toggles (controls which pipelines appear in the scatter)
  const pdiv = document.createElement('div'); pdiv.className = 'cat';
  const popts = PIPES.map(([name, _key, col]) =>
    `<label><input type="checkbox" data-pipe="${name}" checked> <span class="sw" style="background:${col}"></span>${name}</label>`).join('');
  pdiv.innerHTML = `<h3>Pipeline</h3><div class="opts">${popts}</div>`;
  pdiv.querySelectorAll('input[data-pipe]').forEach(cb => {
    cb.onchange = () => { pipeShow[cb.dataset.pipe] = cb.checked; renderScatter(); };
  });
  el.appendChild(pdiv);
  for (const [k, name] of CATS) {
    const div = document.createElement('div'); div.className = 'cat';
    if (k === 'ang') {
      const counts = {};
      for (const d of DATA) counts[d.ang] = (counts[d.ang] || 0) + 1;
      const order = OPTS[k];
      const maxc = Math.max(...order.map(v => counts[v] || 0), 1);
      div.innerHTML = `<h3>${name}</h3><div class="all" id="ang-reset">reset</div><div class="hist"></div>`;
      const hist = div.querySelector('.hist');
      for (const v of order) {
        const c = counts[v] || 0;
        const bar = document.createElement('div'); bar.className = 'hbar';
        bar.innerHTML = `<div class="hcol${state[k].has(v) ? ' on' : ''}" style="height:${Math.round(20 + 80 * c / maxc)}px"></div><div class="hlbl">${v}</div><div class="hn">${c}</div>`;
        bar.onclick = () => { if (state[k].has(v)) state[k].delete(v); else state[k].add(v); bar.querySelector('.hcol').classList.toggle('on'); update(); };
        hist.appendChild(bar);
      }
      div.querySelector('#ang-reset').onclick = () => { state[k] = new Set(OPTS[k]); div.querySelectorAll('.hcol').forEach(c => c.classList.add('on')); update(); };
      el.appendChild(div);
      continue;
    }
    const all = document.createElement('div'); all.className = 'all';
    all.innerHTML = '<button data-on="1">All</button> <button data-on="0">None</button>';
    const opts = OPTS[k].map(v => `<label><input type="checkbox" data-k="${k}" data-v="${v}" checked> ${v}</label>`).join('');
    div.innerHTML = `<h3>${name}</h3><div class="opts">${opts}</div>`;
    div.prepend(all);
    all.querySelectorAll('button').forEach(btn => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const on = btn.dataset.on === '1';
        const boxes = div.querySelectorAll('input[type=checkbox]');
        boxes.forEach(b => { b.checked = on; if (b.checked) state[k].add(b.dataset.v); else state[k].delete(b.dataset.v); });
        update();
      };
    });
    div.querySelectorAll('input[type=checkbox]').forEach(b => {
      b.onchange = () => { if (b.checked) state[k].add(b.dataset.v); else state[k].delete(b.dataset.v); update(); };
    });
    el.appendChild(div);
  }
}

function filtered() {
  return DATA.filter(d => CATS.every(([k]) => state[k].has(d[k])));
}

const tip = document.getElementById('tip');
function renderScatter() {
  const rows = filtered();
  const sp = SPACES[spaceMode];
  const tKey = sp.truth[valueMode];               // rounded = book chip, measured = instrument
  const mIdx = valueMode === 'rounded' ? sp.round : sp.meas;   // same mode on BOTH axes
  const dp = valueMode === 'rounded' ? 1 : 2;                  // tick decimals
  for (let pi = 0; pi < sp.panels.length; pi++) {
    const p = sp.panels[pi];
    const canvas = document.getElementById('sc_' + pi);
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height, ml = 54, mb = 42, mt = 10, mr = 10;
    const pw = W - ml - mr, ph = H - mt - mb;
    ctx.clearRect(0, 0, W, H);
    // Scale to the points actually on screen: Measured (raw) spreads wider than
    // Rounded (snapped chips), and every point is inside the frame in both modes.
    const ci = p.ci;
    let lo, hi;
    if (p.zoom) {
      lo = hueZoom.lo; hi = hueZoom.hi;          // user-controlled; fixed across modes
    } else {
      lo = Infinity; hi = -Infinity;
      for (const d of rows) {
        const tv = d[tKey];
        if (tv && tv[ci] != null) { lo = Math.min(lo, tv[ci]); hi = Math.max(hi, tv[ci]); }
        for (const row of PIPES) {
          const m = d[row[mIdx]];
          if (m && m[ci] != null) { lo = Math.min(lo, m[ci]); hi = Math.max(hi, m[ci]); }
        }
      }
      if (!isFinite(lo) || !isFinite(hi)) { lo = 0; hi = 1; }
      if (hi <= lo) hi = lo + 1;
      const pad = (hi - lo) * 0.05;
      lo -= pad; hi += pad;
    }
    const X = v => ml + (v - lo) / (hi - lo) * pw;
    const Y = v => mt + (hi - v) / (hi - lo) * ph;
    ctx.strokeStyle = '#ccc'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(ml, mt); ctx.lineTo(ml, mt + ph); ctx.lineTo(ml + pw, mt + ph); ctx.stroke();
    ctx.fillStyle = '#666'; ctx.font = '10px sans-serif';
    for (let i = 0; i <= 4; i++) {
      const v = lo + (hi - lo) * i / 4;
      ctx.fillText(v.toFixed(dp), X(v) - 8, mt + ph + 14);
      ctx.fillText(v.toFixed(dp), ml - 32, Y(v) + 3);
    }
    // axis title labels (X = actual, Y = the pipeline value) -- both follow the mode
    ctx.fillStyle = '#111'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('actual ' + p.label, ml + pw / 2, H - 8);
    ctx.save(); ctx.translate(12, mt + ph / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText((valueMode === 'rounded' ? 'rounded ' : 'measured ') + p.label, 0, 0); ctx.restore(); ctx.textAlign = 'left';
    // The truth line: 1:1, dotted. Same convention in both colour spaces -- a point
    // sitting on it is exactly right, and the vertical distance from it is the error.
    ctx.strokeStyle = '#444'; ctx.lineWidth = 1.5; ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#444'; ctx.font = '10px sans-serif';
    ctx.fillText('truth', X(hi) - 36, Y(hi) + 14);
    canvas._pts = [];
    for (const d of rows) {
      const t = d[tKey];
      if (!t || t[ci] == null) continue;
      for (const row of PIPES) {
        const [name, , col, munKey] = row;
        if (!pipeShow[name]) continue;
        const m = d[row[mIdx]];
        if (!m || m[ci] == null) continue;
        const x = X(t[ci]), y = Y(m[ci]);
        ctx.fillStyle = col; ctx.globalAlpha = 0.55;
        ctx.beginPath(); ctx.arc(x, y, 2.2, 0, 6.2832); ctx.fill(); ctx.globalAlpha = 1;
        const where = d[munKey] ? `Munsell ${d[munKey]} \u2192 ${valueMode === 'rounded' ? d.tmun : d.tmun_meas}` : '';
        canvas._pts.push({ x, y, col, tip: `${where} \u00b7 ${p.label} ${m[ci].toFixed(dp)} \u2192 ${t[ci].toFixed(dp)}` });
      }
    }
  }
}
function scatterHover(e) {
  const canvas = e.target;
  if (!canvas._pts) { tip.style.display = 'none'; return; }
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * (canvas.width / rect.width);
  const my = (e.clientY - rect.top) * (canvas.height / rect.height);
  let best = null, bd = 100;
  for (const p of canvas._pts) { const dd = (p.x - mx) ** 2 + (p.y - my) ** 2; if (dd < bd) { bd = dd; best = p; } }
  if (best) {
    tip.textContent = best.tip; tip.style.display = 'block';
    tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px';
    canvas.style.cursor = 'pointer';
  } else { tip.style.display = 'none'; canvas.style.cursor = 'default'; }
}
document.querySelectorAll('canvas[id^=sc_]').forEach(c => { c.addEventListener('mousemove', scatterHover); c.addEventListener('mouseleave', () => tip.style.display = 'none'); });
setValueMode('measured');
document.getElementById('hueIn').onclick = () => zoomHue(1);
document.getElementById('hueOut').onclick = () => zoomHue(-1);
setHueZoom(hueZoom.lo, hueZoom.hi);

let truthSrc = 'prim';
function setTruth(t) { truthSrc = t; update(); }

function update() {
  const rows = filtered();
  const n = rows.length;
  const meanOf = (arr, key) => { const v = arr.filter(d => d[key] != null); return v.length ? v.reduce((a, d) => a + d[key], 0) / v.length : null; };
  const fm = (x) => x == null ? '—' : x.toFixed(2);
  const ts = truthSrc === 'spec' ? 's' : truthSrc === 'book' ? 'b' : '';
  const p = meanOf(rows, ts + 'prod'), c = meanOf(rows, ts + 'cand'), i = meanOf(rows, ts + 'alt');
  const scored = rows.filter(d => d[ts + 'prod'] != null).length;
  const vals = [['production', p], ['candidate', c], ['candidate plus', i]].filter(x => x[1] != null).sort((a, b) => a[1] - b[1]);
  const bestName = vals.length ? vals[0][0] : '—';
  const diff = vals.length > 1 ? (vals[1][1] - vals[0][1]) : 0;
  const tsel = ['prim', 'spec', 'book'];
  const tlab = { prim: 'Spectro \u2192 book (primary)', spec: 'Spectrometer only', book: 'Munsell book only' };
  const tbtns = tsel.map(t => `<button class="tbtn ${truthSrc === t ? 'on' : ''}" onclick="setTruth('${t}')">${tlab[t]}</button>`).join('');
  document.getElementById('cards').innerHTML = `
    <div style="margin:2px 0 10px"><span style="font-size:12px;opacity:.8">Truth source:</span> ${tbtns}</div>
    <div class="card"><div class="lbl">n scored (of ${n} in filter)</div><div class="big">${scored}</div></div>
    <div class="card"><div class="lbl">production dE00</div><div class="big">${fm(p)}</div></div>
    <div class="card"><div class="lbl">candidate dE00</div><div class="big">${fm(c)}</div></div>
    <div class="card"><div class="lbl">candidate plus dE00</div><div class="big">${fm(i)}</div></div>
    <div class="card"><div class="lbl">best pipeline</div><div class="big good">${bestName}</div><div class="lbl">by ${diff.toFixed(2)}</div></div>`;
  const byref = {};
  for (const d of rows) { (byref[d.ref] = byref[d.ref] || []).push(d); }
  const lines = Object.entries(byref).map(([k, v]) => {
    const pp = meanOf(v, ts + 'prod'), cc = meanOf(v, ts + 'cand'), ii = meanOf(v, ts + 'alt');
    return `<tr><td>${k}</td><td>${v.length}</td><td>${fm(pp)}</td><td>${fm(cc)}</td><td>${fm(ii)}</td></tr>`;
  }).join('');
  document.getElementById('breakdown').innerHTML =
    `<h3>By reference (within current filter)</h3><table><tr><th>Reference</th><th>n</th><th>prod dE00</th><th>cand dE00</th><th>cand plus dE00</th></tr>${lines}</table>`;
  renderScatter();
}

buildFilters();
update();
</script></body></html>"""

html = (html.replace('__DATA__', json.dumps(data))
        .replace('__CATS__', json.dumps(CATS))
        .replace('__OPTS__', json.dumps(opts))
        .replace('__SCALER__', json.dumps(SCALER))
        .replace('__CORR_SVG__', corr_svg))
out = os.path.join(OUT, 'scenario.html')
open(out, 'w').write(html)
print(f'wrote scenario.html ({len(data)} rows, {os.path.getsize(out)//1024} KB)')

# The L*a*b* fields are built inside broad `except` clauses, because a bad Munsell
# notation is a legitimate row-level failure. That also hides real bugs, so report
# the coverage every time and refuse to ship a wholly empty one.
_lab_keys = ('tl', 'tb', 'pl', 'cl', 'al', 'pvl', 'cvl', 'avl')
_cov = {k: sum(1 for d in data if d.get(k)) for k in _lab_keys}
print('  L*a*b* coverage: ' + '  '.join(f'{k} {_cov[k]}' for k in _lab_keys))
if not _cov['tb'] or not _cov['pl'] or not _cov['pvl']:
    raise SystemExit('ERROR: L*a*b* columns came out empty -- a conversion helper is failing '
                     '(check that run_eval exports munsell_to_lab and rgb_to_lab)')