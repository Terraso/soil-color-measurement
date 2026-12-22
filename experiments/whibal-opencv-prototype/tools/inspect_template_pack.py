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
"""Print the images and patch geometry stored in the WhiBal template pack."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template-pack", type=Path, default=ROOT / "templates" / "templates.npz")
    parser.add_argument("--json", action="store_true", help="print complete metadata as JSON")
    args = parser.parse_args()
    with np.load(args.template_pack, allow_pickle=False) as pack:
        metadata = json.loads(str(pack["metadata"].item()))
        output = []
        for index, item in enumerate(metadata):
            image = pack[f"image_{index}"]
            record = dict(item)
            record["array_key"] = f"image_{index}"
            record["image_shape_hwc"] = list(image.shape)
            record["image_dtype"] = str(image.dtype)
            record["uncompressed_image_bytes"] = int(image.nbytes)
            output.append(record)
    if args.json:
        print(json.dumps(output, indent=2))
        return
    print(f"Template pack: {args.template_pack}")
    print(f"Templates: {len(output)}")
    for item in output:
        print(f"\n{item['name']}: {item['array_key']}")
        print(f"  Source: {item.get('source_filename', '')}")
        print(f"  Scene: {item.get('scene', '')}")
        print(f"  RGB array: {item['image_shape_hwc']} {item['image_dtype']}")
        print(f"  Uncompressed pixels: {item['uncompressed_image_bytes']:,} bytes")
        for name, quad in item.get("regions", {}).items():
            print(f"  {name} quadrilateral: {quad}")
    print("\nSIFT keypoints/descriptors are not stored; OpenCV recomputes them when the pack loads.")


if __name__ == "__main__":
    main()
