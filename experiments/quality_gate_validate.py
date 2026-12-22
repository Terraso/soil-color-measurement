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
from paths import OUT  # noqa
#!/usr/bin/env python3
"""
Offline, trustworthy validation of the capture-damage quality gate.

Reads outputs/bias_pairs.json (every measured->true Lab pair + state/source/ref +
filename + capture_damaged flag) and re-runs the photo-grouped 5-fold CV comparison
OUTSIDE run_eval, so the numbers can't be confused with the pipeline's own logging:

  - fit the bias correction on ALL training measurements   -> held-out dE00
  - fit on NON-damaged training measurements (the gate)    -> held-out dE00
  both scored on CLEAN held-out measurements (does gating the fit help good photos?),
  and also on ALL held-out (does it hurt the damaged ones?).

If the gated fit <= ungated fit on clean measurements, the gate is justified (it never
hurts, and it keeps unrecoverable blown-highlight photos out of the correction).
"""
import json
import os
import numpy as np
from pipeline.run_eval import fit_bias, apply_bias, deltaE00

pairs = json.load(open(os.path.join(OUT, 'bias_pairs.json')))
# pair = [measured_lab, true_lab, state, source, ref, filename, damaged]
N = len(pairs)
fn = [p[5] for p in pairs]
dmg = [bool(p[6]) for p in pairs]
print(f'loaded {N} measured->true pairs  (damaged={sum(dmg)}, clean={N - sum(dmg)})')

# photo-grouped 5-fold split (same seed as run_eval)
rng = np.random.default_rng(0)
uniq = sorted(set(fn))
rng.shuffle(uniq)
fold_of = {f: k % 5 for k, f in enumerate(uniq)}


def run_cv(train_pred, test_pred):
    errs = []
    for k in range(5):
        tr = [i for i in range(N) if fold_of[fn[i]] != k and train_pred(i)]
        te = [i for i in range(N) if fold_of[fn[i]] == k and test_pred(i)]
        if not tr or not te:
            continue
        W = fit_bias([(pairs[i][0], pairs[i][1], pairs[i][2], pairs[i][3], pairs[i][4]) for i in tr])
        for i in te:
            r = pairs[i]
            errs.append(deltaE00(apply_bias(W, r[0], r[2], r[3], r[4]), r[1]))
    return (float(np.mean(errs)) if errs else float('nan')), len(errs)


clean = lambda i: not dmg[i]  # noqa: E731
print('\nheld-out Lab dE00, scored on CLEAN measurements:')
ug, ugn = run_cv(lambda i: True, clean)
ga, gan = run_cv(clean, clean)
print(f'  fit on ALL train     : {ug:.4f}  (n={ugn})')
print(f'  fit on NON-damaged   : {ga:.4f}  (n={gan})')
print(f'  gate effect          : {ga - ug:+.4f}  (negative = gate helps)')

print('\nheld-out Lab dE00, scored on ALL measurements:')
ug2, n2 = run_cv(lambda i: True, lambda i: True)
ga2, n3 = run_cv(clean, lambda i: True)
print(f'  fit on ALL train     : {ug2:.4f}  (n={n2})')
print(f'  fit on NON-damaged   : {ga2:.4f}  0(n={n3})')

verdict = 'JUSTIFIED (gate helps or is neutral on clean measurements)' if ga <= ug + 1e-9 else \
          'NOT justified on accuracy alone (gate slightly hurts clean) — value is methodological'
print(f'\nverdict: {verdict}')
