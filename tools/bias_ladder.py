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
"""Bias-correction ladder: which scenario features earn their place?

Fits the measured->true Lab bias map with an increasing set of condition features
(global -> +source -> +state -> +ref -> +phone -> +angle) and compares HELD-OUT
accuracy with photo-grouped 5-fold CV (every measurement from one capture lands in
the same fold, so a photo's dry/wet/refs never leak between train and test).

A feature "earns its place" only if it lowers held-out dE00 by more than the fold-to-
fold spread. The book-vs-spectro truth noise (~9.4 dE00) is reported for context: it
bounds how precisely we can measure ABSOLUTE accuracy, not the relative ranking.

Usage: .venv/bin/python tools/bias_ladder.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'outputs')
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))

from run_eval import deltaE00, REF_COND  # noqa: E402

# ---- load the measured->true pairs (saved by run_eval) ----
bp = json.load(open(os.path.join(OUT, 'bias_pairs.json')))  # [ml, tl, state, source, ref, filename, damaged]
res = {r['filename']: r for r in csv.DictReader(open(os.path.join(OUT, 'results.csv')))}

DEVICES = []
ANGBANDS = ['0-14', '14-25', '25-40', '40+']


def ang_band(fn):
    a = res.get(fn, {}).get('angle', '')
    try:
        a = float(a)
    except (TypeError, ValueError):
        return None
    return '0-14' if a < 14 else '14-25' if a < 25 else '25-40' if a < 40 else '40+'


# build records: (ml, tl, state, source, ref, filename, damaged, device, angband)
recs = []
for ml, tl, state, source, ref, fn, dmg in bp:
    r = res.get(fn, {})
    dev = (r.get('device') or '?').strip() or '?'
    recs.append({'ml': np.asarray(ml, float), 'tl': np.asarray(tl, float), 'state': state,
                 'source': source, 'ref': ref, 'fn': fn, 'dmg': bool(dmg),
                 'dev': dev, 'ang': ang_band(fn)})
for d in {x['dev'] for x in recs}:
    DEVICES.append(d)

# categories for one-hot (drop the base level to avoid collinearity with the intercept)
DEV_C = DEVICES[1:] if len(DEVICES) > 1 else []
ANG_C = ANGBANDS[1:]


def feat(x, use):
    L, a, b = [float(t) for t in x['ml']]
    base = [L, a, b, L * L, a * a, b * b, L * a, L * b, a * b, 1.0]
    if use.get('state'):
        base += [1.0 if x['state'] == 'Dry' else 0.0]
    if use.get('source'):
        base += [1.0 if x['source'] == 'raw' else 0.0]
    if use.get('ref'):
        base += [1.0 if x['ref'] == t else 0.0 for t in REF_COND]
    if use.get('phone'):
        base += [1.0 if x['dev'] == t else 0.0 for t in DEV_C]
    if use.get('angle'):
        base += [1.0 if x['ang'] == t else 0.0 for t in ANG_C]
    return np.array(base)


def run_cv(use, clean_only=True):
    """Photo-grouped 5-fold held-out dE00. Returns (mean, std-across-folds, n)."""
    data = [x for x in recs if (x['ang'] is not None or not use.get('angle')) and (not clean_only or not x['dmg'])]
    folds = sorted({x['fn'] for x in data})
    rng = np.random.default_rng(0)
    rng.shuffle(folds)
    fn_fold = {fn: k % 5 for k, fn in enumerate(folds)}
    fold_err = []
    for k in range(5):
        te = [x for x in data if fn_fold[x['fn']] == k]
        tr = [x for x in data if fn_fold[x['fn']] != k]
        if not tr or not te:
            continue
        X = np.array([feat(x, use) for x in tr])
        Y = np.array([x['tl'] for x in tr])
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        errs = [deltaE00(feat(x, use) @ W, x['tl']) for x in te]
        fold_err.append(float(np.mean(errs)))
    allerr = []
    for k in range(5):
        te = [x for x in data if fn_fold[x['fn']] == k]
        tr = [x for x in data if fn_fold[x['fn']] != k]
        if not tr or not te:
            continue
        X = np.array([feat(x, use) for x in tr]); Y = np.array([x['tl'] for x in tr])
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        allerr += [deltaE00(feat(x, use) @ W, x['tl']) for x in te]
    return float(np.mean(allerr)), float(np.std(fold_err)), len(allerr)


LADDER = [
    ('global (Lab only)', {}),
    ('+ source (RAW/JPEG)', {'source': 1}),
    ('+ source + state', {'source': 1, 'state': 1}),
    ('+ source + state + ref  [current]', {'source': 1, 'state': 1, 'ref': 1}),
    ('+ phone (device)', {'source': 1, 'state': 1, 'ref': 1, 'phone': 1}),
    ('+ sun angle', {'source': 1, 'state': 1, 'ref': 1, 'angle': 1}),
    ('+ phone + sun angle', {'source': 1, 'state': 1, 'ref': 1, 'phone': 1, 'angle': 1}),
]

print('BIAS-CORRECTION LADDER — held-out Lab dE00 (photo-grouped 5-fold, lower = better)')
print(f'  ({len(recs)} measured→true pairs, {len(folds) if "folds" in dir() else len({x["fn"] for x in recs})} photos)\n')
print(f'  {"feature set":40} {"held-out dE00":>13} {"fold spread":>12} {"n":>6}')
results = []
for name, use in LADDER:
    m, sd, n = run_cv(use)
    results.append((m, sd, n, name))
    print(f'  {name:40} {m:13.3f} {sd:12.3f} {n:6d}')

results.sort()
best = results[0]
print(f'\n  BEST: {best[3]}  — held-out {best[0]:.3f} dE00')
base = [r for r in results if r[3].startswith('global (Lab')][0]
cur = [r for r in results if '[current]' in r[3]][0]
print(f'  global vs current : {base[0]:.3f} -> {cur[0]:.3f}  (condition features buy {base[0]-cur[0]:+.3f})')
print(f'  current vs best   : {cur[0]:.3f} -> {best[0]:.3f}  (extra scenario features buy {cur[0]-best[0]:+.3f})')
print(f'\n  context: book-vs-spectro truth noise ~9.4 dE00 (bounds absolute accuracy, not this ranking)')
print(f'  devices seen: {DEVICES}')