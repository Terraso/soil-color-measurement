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
"""SpyderChecker fit diagnostic.

Compares fit models (measured RGB -> SpyderCheckr reference) on two axes:
  - chart residual: how well the fit reproduces the 24 known patches (in-sample fit)
  - soil ΔE00: the real goal — corrected soil snapped to a chip vs. ground truth
If chart residual is low but soil ΔE00 high -> the fit is overfit to the chart and
doesn't generalize to soil. If a simpler fit has higher chart residual but lower soil
ΔE00, it generalizes better."""
import csv, json, os, re
import numpy as np
import colour
import run_eval as R

C_xy, D65_xy = np.array([0.3101, 0.3162]), np.array([0.3127, 0.3290])
def m2l(spec):
    s = (spec or '').strip()
    m = re.match(r'^N\s*([\d.]+)\s*/?\d*$', s)
    if m:  # neutral gray
        V = float(m.group(1))
        Y = (1.2219*V - 0.23111*V**2 + 0.23951*V**3 - 0.021009*V**4 + 0.0008404*V**5) / 100.0
        Y = max(1e-4, min(1.0, Y))
        L = 116*Y**(1/3) - 16 if Y > 0.008856 else 903.3*Y
        return np.array([L, 0.0, 0.0])
    XYZ_C = colour.xyY_to_XYZ(colour.munsell_colour_to_xyY(s))
    XYZ_D65 = colour.chromatic_adaptation(XYZ_C, colour.xy_to_XYZ(C_xy), colour.xy_to_XYZ(D65_xy))
    return colour.XYZ_to_Lab(XYZ_D65)

HERE = os.path.dirname(os.path.abspath(__file__))
SP = np.array(R.SPYDER_REF, float)          # (24,3) known reference
GREY_RAMP = list(range(18, 24))             # neutral patches in SPYDER_REF

# palette for snapping corrected soil to the nearest valid chip
palette = json.load(open(os.path.join(DATA, 'palette.json')))
PAL_SPECS = [p['spec'] for p in palette]
PAL_LAB = np.array([m2l(s) for s in PAL_SPECS])
def snap_chip(lab):
    q = np.tile(np.asarray(lab, float), (len(PAL_LAB), 1))
    d = colour.delta_E(q, PAL_LAB, method='CIE 2000')
    i = int(np.argmin(d))
    return PAL_SPECS[i], PAL_LAB[i], float(d[i])

# ---- fit models: fit(measured)->coef ; apply(px,coef)->corrected RGB (0-255)
def fit_gain(m):            # per-channel least-squares gain (3 params)
    return (SP * m).sum(0) / (m * m).sum(0)
def apply_gain(px, g):      return np.clip(px * g, 0, 255)

def fit_gain_neutral(m):    # gain from the neutral grey-ramp patches only
    mm = m[GREY_RAMP]; rr = SP[GREY_RAMP]
    return (rr * mm).sum(0) / (mm * mm).sum(0)

def fit_matrix(m):          # 3x3 cross-channel linear (9 params)
    M, *_ = np.linalg.lstsq(m, SP, rcond=None)
    return M
def apply_matrix(px, M):    return np.clip(px @ M, 0, 255)

def fit_ml(m):              # multilinear (current app fit)
    return R.fit_spyder_multivariate(m)
def apply_ml(px, coef):     return R.apply_spyder_multivariate(px, coef)

def fit_ml_neutral(m):      # multilinear but upweighting the neutral grey ramp
    w = np.ones(24); w[GREY_RAMP] = 4.0
    X = R._ml_features(m / 255.0); ref = SP / 255.0
    coef, *_ = np.linalg.lstsq(X * w[:, None], ref * w[:, None], rcond=None)
    return coef

def fit_ml_on(m, ref):      # multilinear on an arbitrary (subset) meas/ref pair
    X = R._ml_features(m / 255.0)
    coef, *_ = np.linalg.lstsq(X, ref / 255.0, rcond=None)
    return coef

MODELS = [
    ('per-channel gain (all 24)',      fit_gain,         apply_gain),
    ('gain from neutral ramp only',    fit_gain_neutral, apply_gain),
    ('3x3 matrix (all 24)',            fit_matrix,       apply_matrix),
    ('multilinear (current)',          fit_ml,           apply_ml),
    ('multilinear, neutral-weighted',  fit_ml_neutral,   apply_ml),
]

# ---- gather photos with SpyderChecker + a soil + valid truth
ann = json.load(open(os.path.join(DATA, 'annotations.json')))
man = {r['filename']: r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
data = []
for fn, a in ann.items():
    rois = a.get('rois', {})
    if 'SpyderChecker24' not in rois:
        continue
    m = man.get(fn)
    if not m or not m.get('local_path'):
        continue
    path = os.path.join(ROOT, m['local_path'])
    if not os.path.exists(path):
        continue
    state = (m.get('state') or '').lower()
    soil_name = 'Wet soil' if state == 'wet' else 'Dry soil' if state == 'dry' else None
    if not soil_name or soil_name not in rois:
        continue
    truth = (m.get('ground_truth_munsell') or '').strip()
    if not truth or '---' in truth:
        continue
    try:
        arr = R.load_srgb_array(path)
    except Exception:
        arr = R.decode_raw_srgb(path)
    if arr is None:
        continue
    meas = R.sample_spyder(arr, rois['SpyderChecker24']['pts'])
    if meas is None:
        continue
    meas = np.array(meas, float).reshape(24, 3)
    soil = R.extract_pixels_from(arr, rois[soil_name]['pts'])
    if len(soil) == 0:
        continue
    data.append({'fn': fn, 'meas': meas, 'soil': soil, 'truth': truth})

print(f'photos with SpyderChecker + soil + valid truth: {len(data)}')
tLabs = [m2l(d['truth']) for d in data]

print(f'\n{"fit model":30} {"chart resid":>12} {"soil dE00":>10}   n')
print('-' * 62)
for name, fitf, appf in MODELS:
    chart = []; sde = []
    for d, tl in zip(data, tLabs):
        coef = fitf(d['meas'])
        fitted = appf(d['meas'], coef)
        chart.append(float(np.sqrt(np.mean((fitted - SP) ** 2))))
        corr = appf(d['soil'], coef)
        s = R.reduce_candidate_mean(corr)     # plain mean (spyder uses this)
        if s is None:
            continue
        _, clab, _ = snap_chip(R.rgb_to_lab(s))
        sde.append(R.deltaE00(clab, tl))
    print(f'{name:30} {np.mean(chart):12.1f} {np.mean(sde):10.2f}   {len(sde)}')

# hold-out chart generalization: fit on 23 patches, predict the 24th (multilinear)
print('\nmultilinear hold-out chart residual (fit on 23, predict 1):')
errs = []
for d in data:
    m = d['meas']
    for k in range(24):
        idx = [i for i in range(24) if i != k]
        coef = fit_ml_on(m[idx], SP[idx])
        pred = apply_ml(m[k:k+1], coef)[0]
        errs.append(float(np.sqrt(np.mean((pred - SP[k]) ** 2))))
print(f'   mean hold-out patch residual: {np.mean(errs):.1f} (0-255)  — vs in-sample chart residual above')
