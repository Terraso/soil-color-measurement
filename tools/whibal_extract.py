#!/usr/bin/env python3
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
"""Locate a WhiBal card in saved photos and extract patch colors, fully offline.

Examples:
    .venv/bin/python tools/whibal_extract.py photo.jpg --output colors.json
    .venv/bin/python tools/whibal_extract.py /path/to/photos --output colors.json \
        --preview-dir whibal-previews

JPEG, PNG, HEIC/HEIF, and DNG inputs are supported. Directories are searched
recursively. No network access is used.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pillow_heif

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT  # noqa: E402
from pipeline.image_io import decode_raw_srgb  # noqa: E402
from pipeline.whibal_extract import extract_card  # noqa: E402
from pipeline.whibal_opencv import (  # noqa: E402
    OpenCVWhiBalDetector,
    load_template_pack,
    shrink_quad,
)

pillow_heif.register_heif_opener()
SUPPORTED = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".dng", ".tif", ".tiff"}
DEFAULT_TEMPLATE_PACK = ROOT / "templates" / "templates.npz"
if not DEFAULT_TEMPLATE_PACK.exists():
    DEFAULT_TEMPLATE_PACK = ROOT / "outputs" / "whibal_baseline" / "templates.npz"


def load_photo(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".dng":
        image = decode_raw_srgb(str(path))
        if image is None:
            raise ValueError("Could not decode DNG")
        return image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def input_photos(inputs):
    for value in inputs:
        path = Path(value).expanduser()
        if path.is_dir():
            yield from sorted(
                candidate for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in SUPPORTED
            )
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(path)


def save_previews(destination: Path, image, extraction, template) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 1600 / max(image.shape[:2]))
    display = image
    if scale < 1:
        import cv2
        display = cv2.resize(
            image,
            (round(image.shape[1] * scale), round(image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
    original = Image.fromarray(display).convert("RGB")
    draw = ImageDraw.Draw(original)
    card = [(float(x * scale), float(y * scale)) for x, y in extraction.card_quad]
    draw.line(card + [card[0]], fill="#00DD55", width=4)
    colors = {"gray": "#FFAA00", "black": "#FF50B0", "white": "#00AAFF"}
    for name, patch in extraction.patches.items():
        quad = [(float(x * scale), float(y * scale)) for x, y in patch.quad]
        draw.line(quad + [quad[0]], fill=colors[name], width=3)
        draw.text((quad[0][0] + 4, quad[0][1] + 4), name, fill=colors[name])
    original.save(destination, quality=90)

    rectified = Image.fromarray(extraction.rectified_card).convert("RGB")
    draw = ImageDraw.Draw(rectified)
    for name, region in template.regions.items():
        quad = [tuple(point) for point in shrink_quad(region, 0.70)]
        draw.line(quad + [quad[0]], fill=colors[name], width=3)
        draw.text((quad[0][0] + 4, quad[0][1] + 4), name, fill=colors[name])
    rectified.save(destination.with_name(destination.stem + "_rectified.jpg"), quality=90)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="saved photo(s) or directories")
    parser.add_argument("--template-pack", type=Path, default=DEFAULT_TEMPLATE_PACK)
    parser.add_argument("--output", type=Path, default=Path("whibal_colors.json"))
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--max-image-edge", type=int, default=1600)
    args = parser.parse_args()

    templates = load_template_pack(args.template_pack)
    detector = OpenCVWhiBalDetector(templates, max_image_edge=args.max_image_edge)
    templates_by_name = {template.name: template for template in templates}
    results = []
    errors = 0
    for path in input_photos(args.inputs):
        result = {"photo": str(path), "detected": False}
        try:
            image = load_photo(path)
            detection = detector.detect(image)
            result["detected"] = detection.accepted
            result["detection"] = detection.metadata()
            if detection.accepted:
                template = templates_by_name[detection.template]
                extraction = extract_card(image, template, detection)
                result["reference"] = extraction.to_dict()
                if args.preview_dir:
                    token = hashlib.md5(str(path).encode("utf-8")).hexdigest()[:8]
                    save_previews(
                        args.preview_dir / f"{path.stem}_{token}.jpg",
                        image,
                        extraction,
                        template,
                    )
                colors = {
                    name: patch.to_dict()["median_hex"]
                    for name, patch in extraction.patches.items()
                }
                print(f"{path}: card found; {colors}")
            else:
                print(f"{path}: no reliable WhiBal card found ({detection.reason})")
        except Exception as error:  # Continue batch processing and record bad inputs.
            errors += 1
            result["error"] = str(error)
            print(f"{path}: ERROR: {error}", file=sys.stderr)
        results.append(result)

    document = {
        "schema_version": 1,
        "color_space": "observed sRGB from the decoded photograph; CIELAB uses D65",
        "template_pack": str(args.template_pack),
        "photos": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(f"Wrote {args.output} ({len(results)} photos, {errors} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
