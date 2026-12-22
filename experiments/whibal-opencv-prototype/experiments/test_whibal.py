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
"""Fast, synthetic tests for the offline WhiBal locator and patch sampler."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.whibal_extract import delta_e00, extract_card, measure_polygon  # noqa: E402
from pipeline.whibal_opencv import (  # noqa: E402
    OpenCVWhiBalDetector,
    load_template_pack,
    make_template,
    order_quad,
    quad_iou,
    save_template_pack,
    shrink_quad,
)


class WhiBalGeometryTests(unittest.TestCase):
    def setUp(self):
        self.quad = np.array([[10, 10], [110, 10], [110, 60], [10, 60]], dtype=float)

    def test_order_and_iou(self):
        reordered = order_quad(self.quad[[2, 0, 3, 1]])
        np.testing.assert_array_equal(reordered, self.quad)
        self.assertAlmostEqual(quad_iou(self.quad, self.quad[[2, 0, 3, 1]]), 1.0)
        self.assertEqual(quad_iou(self.quad, self.quad + [1000, 1000]), 0.0)

    def test_shrink_preserves_center(self):
        np.testing.assert_allclose(
            shrink_quad(self.quad, 0.5).mean(axis=0), self.quad.mean(axis=0)
        )

    def test_polygon_color_measurement(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[:] = [20, 40, 60]
        measurement = measure_polygon(image, self.quad)
        np.testing.assert_array_equal(measurement.median_srgb, [20, 40, 60])
        self.assertEqual(delta_e00([20, 40, 60], [20, 40, 60]), 0.0)


class WhiBalEndToEndTests(unittest.TestCase):
    def make_card_and_template(self):
        rng = np.random.default_rng(42)
        card = rng.integers(45, 190, size=(150, 240, 3), dtype=np.uint8)
        regions = {
            "gray": [[20, 20], [70, 20], [70, 70], [20, 70]],
            "black": [[90, 20], [140, 20], [140, 70], [90, 70]],
            "white": [[160, 20], [210, 20], [210, 70], [160, 70]],
        }
        card[20:71, 20:71] = [120, 120, 120]
        card[20:71, 90:141] = [10, 10, 10]
        card[20:71, 160:211] = [240, 240, 240]
        corners = [[0, 0], [239, 0], [239, 149], [0, 149]]
        sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=12)
        template = make_template(
            "synthetic",
            card,
            corners,
            sift,
            long_edge=240,
            patch_regions=regions,
        )
        return card, template

    def test_template_pack_round_trip(self):
        _, template = self.make_card_and_template()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "templates.npz"
            save_template_pack(path, [template])
            loaded = load_template_pack(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].name, "synthetic")
        self.assertEqual(set(loaded[0].regions), {"gray", "black", "white"})
        np.testing.assert_array_equal(loaded[0].image, template.image)

    def test_detect_rectify_and_extract(self):
        card, template = self.make_card_and_template()
        scene = np.full((360, 520, 3), 180, dtype=np.uint8)
        card_corners = np.array(
            [[0, 0], [card.shape[1] - 1, 0], [card.shape[1] - 1, card.shape[0] - 1], [0, card.shape[0] - 1]],
            dtype=np.float32,
        )
        destination = np.array(
            [[90, 55], [370, 85], [335, 290], [65, 245]], dtype=np.float32
        )
        matrix = cv2.getPerspectiveTransform(card_corners, destination)
        warped = cv2.warpPerspective(card, matrix, (scene.shape[1], scene.shape[0]))
        mask = cv2.warpPerspective(
            np.full(card.shape[:2], 255, dtype=np.uint8),
            matrix,
            (scene.shape[1], scene.shape[0]),
        )
        scene[mask > 0] = warped[mask > 0]

        detection = OpenCVWhiBalDetector([template], ratio_test=0.78).detect(scene)
        self.assertTrue(detection.accepted, detection.reason)
        self.assertGreater(quad_iou(destination, detection.quad), 0.75)
        extraction = extract_card(scene, template, detection)
        expected = {"gray": 120, "black": 10, "white": 240}
        for name, value in expected.items():
            np.testing.assert_allclose(
                extraction.patches[name].median_srgb, [value, value, value], atol=3
            )


if __name__ == "__main__":
    unittest.main()
