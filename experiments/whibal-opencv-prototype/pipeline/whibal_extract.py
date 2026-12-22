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
"""Rectify a detected WhiBal card and measure its grey, black, and white patches."""
from dataclasses import dataclass
from typing import Dict, Sequence

import colour
import cv2
import numpy as np

from pipeline.whibal_opencv import Detection, Template, shrink_quad


PATCH_NAMES = ("gray", "black", "white")


def srgb_to_linear(rgb: Sequence[float]) -> np.ndarray:
    value = np.asarray(rgb, dtype=float) / 255.0
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb: Sequence[float]) -> np.ndarray:
    xyz = colour.sRGB_to_XYZ(np.asarray(rgb, dtype=float) / 255.0)
    return colour.XYZ_to_Lab(xyz)


def delta_e00(a: Sequence[float], b: Sequence[float]) -> float:
    return float(colour.delta_E(rgb_to_lab(a), rgb_to_lab(b), method="CIE 2000"))


@dataclass
class PatchMeasurement:
    name: str
    quad: np.ndarray
    median_srgb: np.ndarray
    mean_srgb: np.ndarray
    std_srgb: np.ndarray
    pixel_count: int
    highlight_fraction: float
    shadow_fraction: float
    luminance_p10: float
    luminance_p90: float
    warnings: Sequence[str]

    def to_dict(self) -> dict:
        median = [float(value) for value in self.median_srgb]
        lab = rgb_to_lab(median)
        return {
            "median_srgb": [int(round(value)) for value in median],
            "median_hex": "#" + "".join(f"{int(round(value)):02X}" for value in median),
            "median_linear_srgb": [float(value) for value in srgb_to_linear(median)],
            "median_lab_d65": [float(value) for value in lab],
            "mean_srgb": [float(value) for value in self.mean_srgb],
            "std_srgb": [float(value) for value in self.std_srgb],
            "pixel_count": self.pixel_count,
            "highlight_fraction": self.highlight_fraction,
            "shadow_fraction": self.shadow_fraction,
            "luminance_p10": self.luminance_p10,
            "luminance_p90": self.luminance_p90,
            "quad": self.quad.tolist(),
            "warnings": list(self.warnings),
        }


def measure_polygon(
    image: np.ndarray,
    points: Sequence[Sequence[float]],
    name: str = "patch",
    shrink: float = 0.70,
) -> PatchMeasurement:
    """Measure the median and distribution of pixels inside a polygon."""
    quad = shrink_quad(points, shrink)
    height, width = image.shape[:2]
    x0 = max(0, int(np.floor(quad[:, 0].min())))
    x1 = min(width, int(np.ceil(quad[:, 0].max())) + 1)
    y0 = max(0, int(np.floor(quad[:, 1].min())))
    y1 = min(height, int(np.ceil(quad[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{name} region lies outside the image")
    local = quad - np.array([x0, y0], dtype=np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(local).astype(np.int32), 255)
    pixels = image[y0:y1, x0:x1][mask > 0].astype(float)
    if not len(pixels):
        raise ValueError(f"{name} region contains no pixels")
    median = np.median(pixels, axis=0)
    luminance = pixels @ np.array([0.2126, 0.7152, 0.0722])
    highlight = float(np.mean(pixels.max(axis=1) >= 254))
    shadow = float(np.mean(pixels.min(axis=1) <= 1))
    p10, p90 = [float(value) for value in np.percentile(luminance, [10, 90])]
    warnings = []
    if len(pixels) < 50:
        warnings.append("too_few_pixels")
    if highlight > 0.02:
        warnings.append("highlight_clipping")
    if shadow > 0.02:
        warnings.append("shadow_clipping")
    if p90 - p10 > 40:
        warnings.append("uneven_patch")
    return PatchMeasurement(
        name=name,
        quad=quad,
        median_srgb=median,
        mean_srgb=pixels.mean(axis=0),
        std_srgb=pixels.std(axis=0),
        pixel_count=len(pixels),
        highlight_fraction=highlight,
        shadow_fraction=shadow,
        luminance_p10=p10,
        luminance_p90=p90,
        warnings=warnings,
    )


@dataclass
class CardExtraction:
    template: str
    card_quad: np.ndarray
    patches: Dict[str, PatchMeasurement]
    rectified_card: np.ndarray

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "card_quad": self.card_quad.tolist(),
            "patches": {name: patch.to_dict() for name, patch in self.patches.items()},
        }


def extract_card(
    image: np.ndarray,
    template: Template,
    detection: Detection,
    shrink: float = 0.70,
) -> CardExtraction:
    """Warp the detected card back to its template and sample annotated patch ROIs."""
    if not detection.accepted or detection.quad is None:
        raise ValueError("Color extraction requires an accepted card detection")
    missing = [name for name in PATCH_NAMES if name not in template.regions]
    if missing:
        raise ValueError(f"Template {template.name!r} lacks patch regions: {', '.join(missing)}")
    height, width = template.image.shape[:2]
    # Detection corners retain the template's physical corner order. Do not
    # spatially reorder them here or the perspective mapping will be wrong.
    template_to_photo = cv2.getPerspectiveTransform(template.corners, detection.quad)
    photo_to_template = np.linalg.inv(template_to_photo)
    rectified = cv2.warpPerspective(image, photo_to_template, (width, height))
    patches = {}
    for name in PATCH_NAMES:
        measured = measure_polygon(rectified, template.regions[name], name=name, shrink=shrink)
        # Report each sampled region in the original photo's coordinates as well.
        measured.quad = cv2.perspectiveTransform(
            measured.quad.reshape(-1, 1, 2), template_to_photo
        ).reshape(4, 2)
        patches[name] = measured
    return CardExtraction(
        template=template.name,
        card_quad=detection.quad.copy(),
        patches=patches,
        rectified_card=rectified,
    )
