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
"""Detect a Munsell Soil-Color Chart's orientation from its lightness/saturation ramps.

A Munsell chart page is a value x chroma grid of chips. The VALUE axis has a strong
lightness ramp (light high-value <-> dark low-value) and the CHROMA axis has a strong
saturation ramp (saturated high-chroma <-> gray low-chroma). Sampling the sheet and
finding these two ramps tells us which way the card is oriented, so we can map each
square to its known Munsell value/chroma regardless of rotation/flip.

(The chips also have circular holes punched through them showing the soil behind —
so chip sampling must avoid the hole centres.)
"""
import numpy as np


def _profiles(roi):
    a = roi.astype(np.float64)
    lum = 0.2126*a[:, :, 0] + 0.7152*a[:, :, 1] + 0.0722*a[:, :, 2]
    mx = a.max(axis=2); mn = a.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    # per-column (x) and per-row (y) means, smoothed to ignore the holes/paper gaps
    def smooth(p):
        k = max(3, len(p)//10 | 1)
        ker = np.ones(k)/k
        return np.convolve(p, ker, mode='valid')
    return smooth(lum.mean(axis=0)), smooth(sat.mean(axis=0)), \
           smooth(lum.mean(axis=1)), smooth(sat.mean(axis=1))


def _ramp(p):
    """(range, signed change) of a profile. Sign compares the first vs last third
    (robust to the irregular chip layout / holes, unlike single endpoints)."""
    n = len(p)
    k = max(1, n // 3)
    a = float(np.mean(p[:k]))
    b = float(np.mean(p[-k:]))
    return float(p.max() - p.min()), (b - a)


def munsell_orientation(roi):
    """Return the chart's orientation as {value_axis, value_dir, chroma_axis, chroma_dir}.

    The CHROMA axis is the one with the stronger SATURATION ramp (saturated high-chroma
    <-> gray low-chroma) — lightness alone is ambiguous because chips run light->dark
    diagonally. The VALUE axis is the other axis. Directions are reported as the sign of
    the end-to-end change (lightness for value, saturation for chroma) along that axis.
    """
    x_lum, x_sat, y_lum, y_sat = _profiles(roi)
    x_sr, x_ss = _ramp(x_sat); y_sr, y_ss = _ramp(y_sat)
    x_lr, x_ls = _ramp(x_lum); y_lr, y_ls = _ramp(y_lum)

    # chroma axis = stronger saturation ramp
    if x_sr >= y_sr:
        chroma_axis, chroma_sign = 'x', x_ss
        value_axis, value_sign = 'y', y_ls
    else:
        chroma_axis, chroma_sign = 'y', y_ss
        value_axis, value_sign = 'x', x_ls

    return {
        'value_axis': value_axis,
        'value_dir': +1 if value_sign > 0 else -1,   # +1: higher Munsell value toward +axis
        'value_ramp': x_lr if value_axis == 'x' else y_lr,
        'chroma_axis': chroma_axis,
        'chroma_dir': +1 if chroma_sign > 0 else -1, # +1: higher chroma toward +axis
        'chroma_ramp': x_sr if chroma_axis == 'x' else y_sr,
        'lightness_ramps': {'x': x_lr, 'y': y_lr},
        'saturation_ramps': {'x': x_sr, 'y': y_sr},
    }
