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
"""Does the bias correction generalise to SOILS it has never seen?

The reported accuracy comes from photo-grouped 5-fold CV: every measurement from one
capture lands in the same fold. That stops a photo leaking into its own test set -- but
it does NOT stop the model recognising a SOIL it saw 100 times in training. Because each
soil is shot ~100 times across photos, photo-grouped CV can still look good while the
model is partly memorising soil identity.

This compares, on identical data and the identical model:

  photo-grouped CV    the number we currently report
  sample-grouped CV   all measurements of one soil land in the same fold
  soil holdout        fit on N soils, test on completely unseen soils (repeated)

If sample-grouped and soil-holdout land near photo-grouped, the model is learning a
device/light transfer and the reported number is honest. If they are much worse, we have
been over-tuning against a library the model has effectively already seen.

Usage: .venv/bin/python tools/holdout_test.py
"""
import csv
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
from run_eval import fit_bias, apply_bias, deltaE00  # noqa: E402

PAIRS = os.path.join(OUT, 'bias_pairs.json')
MAN = os.path.join(DATA, 'manifest.csv')


def load():
    man = {r['filename']: r for r in csv.DictReader(open(MAN))}
    rows = []
    for e in json.load(open(PAIRS)):
        ml, tl, state, source, ref, fn = e[0], e[1], e[2], e[3], e[4], e[5]
        sid = (man.get(fn) or {}).get('id') or fn
        rows.append({'ml': np.asarray(ml, float), 'tl': np.asarray(tl, float),
                     'state': state, 'source': source, 'ref': ref,
                     'fn': fn, 'sample': sid})
    return rows


def score(train, test):
    """Fit on train, measure held-out dE00 on test. None if either side is unusable."""
    if len(train) < 30 or not test:
        return None
    W = fit_bias([(r['ml'], r['tl'], r['state'], r['source'], r['ref']) for r in train])
    return [float(deltaE00(apply_bias(W, r['ml'], r['state'], r['source'], r['ref']), r['tl']))
            for r in test]


def fmt(v):
    a = np.asarray(v)
    return (f'n={len(a):4}  mean {a.mean():5.2f}  median {np.median(a):5.2f}  '
            f'p90 {np.percentile(a, 90):5.2f}')


def by_photo_cv(rows, k=5, seed=0):
    """What we report today: fold = photo."""
    rnd = random.Random(seed)
    fns = sorted({r['fn'] for r in rows}); rnd.shuffle(fns)
    fold = {fn: i % k for i, fn in enumerate(fns)}
    out = []
    for f in range(k):
        te = [r for r in rows if fold[r['fn']] == f]
        tr = [r for r in rows if fold[r['fn']] != f]
        out += score(tr, te) or []
    return out


def by_sample_cv(rows, k=5, seed=0):
    """Fold = soil. Every measurement of a soil lands in the same fold."""
    rnd = random.Random(seed)
    ss = sorted({r['sample'] for r in rows}); rnd.shuffle(ss)
    fold = {s: i % k for i, s in enumerate(ss)}
    out = []
    for f in range(k):
        te = [r for r in rows if fold[r['sample']] == f]
        tr = [r for r in rows if fold[r['sample']] != f]
        out += score(tr, te) or []
    return out


def soil_holdout(rows, test_frac=0.3, repeats=25, seed=0):
    """Fit on some soils, test on entirely unseen soils."""
    rnd = random.Random(seed)
    ss = sorted({r['sample'] for r in rows})
    out, per_rep = [], []
    for i in range(repeats):
        sh = ss[:]; rnd.shuffle(sh)
        n_te = max(2, int(round(len(sh) * test_frac)))
        te_s, tr_s = set(sh[:n_te]), set(sh[n_te:])
        te = [r for r in rows if r['sample'] in te_s]
        tr = [r for r in rows if r['sample'] in tr_s]
        v = score(tr, te)
        if v:
            out += v
            per_rep.append(float(np.mean(v)))
    return out, per_rep


def leave_one_soil_out(rows):
    """Strictest: each soil is tested against a model that never saw it."""
    out = []
    for s in sorted({r['sample'] for r in rows}):
        te = [r for r in rows if r['sample'] == s]
        tr = [r for r in rows if r['sample'] != s]
        out += score(tr, te) or []
    return out


if __name__ == '__main__':
    rows = load()
    samples = sorted({r['sample'] for r in rows})
    print(f'{len(rows)} measurements, {len(samples)} soils, '
          f'{len({r["fn"] for r in rows})} photos\n')

    print('HELD-OUT dE00 (raw Lab, before rounding to a book chip)\n')
    a = by_photo_cv(rows)
    print(f'  photo-grouped CV   (what we report today)   {fmt(a)}')
    b = by_sample_cv(rows)
    print(f'  sample-grouped CV  (fold = soil)            {fmt(b)}')
    c, reps = soil_holdout(rows, 0.3)
    print(f'  30% soil holdout   (repeated x25)           {fmt(c)}')
    print(f'      per-repetition means: {np.mean(reps):.2f} ± {np.std(reps):.2f}  '
          f'(range {min(reps):.2f}–{max(reps):.2f})')
    d = leave_one_soil_out(rows)
    print(f'  leave-one-soil-out (strictest)              {fmt(d)}')

    print(f'\n  the gap that matters (sample-grouped minus photo-grouped): '
          f'{np.mean(b) - np.mean(a):+.2f} dE00')
    print(f'  and the strictest view (LOSO minus photo-grouped):          '
          f'{np.mean(d) - np.mean(a):+.2f} dE00')
    if np.mean(b) - np.mean(a) < 0.4:
        print('\n  -> small gap: the model is mostly learning a device/light transfer,')
        print('     not memorising soils. The photo-grouped number is close to honest.')
    else:
        print('\n  -> material gap: photo-grouped CV is optimistic. Report the sample-grouped')
        print('     or holdout number instead, and treat the current figure as tuned-on-test.')