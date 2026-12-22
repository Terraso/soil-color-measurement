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
"""Image decoding helpers shared by the standalone WhiBal command-line tool."""
from pathlib import Path

import numpy as np


def _linear_to_srgb(values: np.ndarray) -> np.ndarray:
    """Convert linear-light values in [0, 1] to sRGB values in [0, 255]."""
    values = np.clip(values, 0, 1)
    return np.where(
        values <= 0.0031308,
        12.92 * values,
        1.055 * values ** (1 / 2.4) - 0.055,
    ) * 255


def decode_raw_srgb(path) -> np.ndarray:
    """Decode a DNG to an HxWx3 uint8 sRGB array, or return None on failure.

    This mirrors the existing soil-color evaluation's approximation of the app
    pipeline: bilinear demosaic, camera white balance, and an sRGB color matrix.
    It is not byte-identical to every mobile RAW decoder.
    """
    try:
        import rawpy
        with rawpy.imread(str(Path(path))) as raw:
            linear = raw.postprocess(
                demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                use_camera_wb=True,
                output_bps=16,
                no_auto_bright=False,
                gamma=(1, 1),
                output_color=rawpy.ColorSpace.sRGB,
            )
        return np.clip(_linear_to_srgb(linear.astype(np.float64) / 65535.0), 0, 255).astype(np.uint8)
    except Exception:
        return None
