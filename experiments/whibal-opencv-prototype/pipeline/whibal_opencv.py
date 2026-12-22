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
"""Offline WhiBal card location using SIFT matching and a planar homography.

This module deliberately stops at locating the card. Patch geometry and colour
measurement are separate, deterministic steps built on the returned quadrilateral.
"""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


Quad = np.ndarray


def order_quad(points: Sequence[Sequence[float]]) -> Quad:
    """Return four convex corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # The sum/difference method is stable for the mildly perspectival card outlines
    # used here. Fall back to angular ordering for a diamond with tied extrema.
    sums = pts.sum(axis=1)
    diffs = pts[:, 0] - pts[:, 1]
    indices = [np.argmin(sums), np.argmax(diffs), np.argmax(sums), np.argmin(diffs)]
    if len(set(int(i) for i in indices)) == 4:
        return pts[indices].astype(np.float32)

    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    ordered = pts[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    ordered = np.roll(ordered, -start, axis=0)
    # Ensure the order follows TL -> TR -> BR -> BL rather than its reverse.
    if ordered[1, 0] < ordered[-1, 0]:
        ordered = np.roll(ordered[::-1], 1, axis=0)
    return ordered.astype(np.float32)


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    return float(abs(cv2.contourArea(np.asarray(points, dtype=np.float32).reshape(-1, 1, 2))))


def quad_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Intersection-over-union for two convex quadrilaterals, independent of corner order."""
    qa = order_quad(a).reshape(-1, 1, 2)
    qb = order_quad(b).reshape(-1, 1, 2)
    area_a = polygon_area(qa)
    area_b = polygon_area(qb)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    try:
        intersection, _ = cv2.intersectConvexConvex(qa, qb)
    except cv2.error:
        return 0.0
    intersection = abs(float(intersection))
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def quad_edge_lengths(points: Sequence[Sequence[float]]) -> List[float]:
    q = order_quad(points)
    return [float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4)]


def shrink_quad(points: Sequence[Sequence[float]], factor: float) -> Quad:
    """Move a region's corners toward its centre to avoid patch edges."""
    if not 0 < factor <= 1:
        raise ValueError("Shrink factor must be in (0, 1]")
    quad = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = quad.mean(axis=0)
    return (centre + (quad - centre) * factor).astype(np.float32)


@dataclass
class Template:
    name: str
    image: np.ndarray
    keypoints: Sequence[cv2.KeyPoint]
    descriptors: np.ndarray
    source_filename: str = ""
    scene: str = ""
    regions: Dict[str, Quad] = field(default_factory=dict)

    @property
    def corners(self) -> Quad:
        height, width = self.image.shape[:2]
        return np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )


@dataclass
class Detection:
    accepted: bool
    quad: Optional[Quad]
    template: str = ""
    good_matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    reprojection_error: float = 0.0
    template_coverage: float = 0.0
    score: float = 0.0
    reason: str = "no_match"

    def metadata(self) -> dict:
        result = asdict(self)
        result.pop("quad", None)
        result["quad"] = self.quad.tolist() if self.quad is not None else None
        return result


def _template_features(name: str, image: np.ndarray, sift: cv2.SIFT):
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = grey.shape
    # Exclude the outermost pixels: annotation outlines can include background.
    mask = np.zeros(grey.shape, dtype=np.uint8)
    inset_x = max(1, round(width * 0.01))
    inset_y = max(1, round(height * 0.01))
    mask[inset_y : height - inset_y, inset_x : width - inset_x] = 255
    keypoints, descriptors = sift.detectAndCompute(grey, mask)
    if descriptors is None or len(keypoints) < 4:
        raise ValueError(f"Template {name!r} has too few SIFT features")
    return keypoints, descriptors


def make_template(
    name: str,
    image: np.ndarray,
    card_quad: Sequence[Sequence[float]],
    sift: cv2.SIFT,
    long_edge: int = 900,
    source_filename: str = "",
    scene: str = "",
    patch_regions: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
) -> Template:
    """Perspective-correct an annotated card and compute its SIFT features.

    Optional patch annotations are transformed into the same template coordinate
    system, allowing detected cards to be rectified and sampled without another
    learned model.
    """
    quad = order_quad(card_quad)
    edges = quad_edge_lengths(quad)
    landscape = (edges[0] + edges[2]) >= (edges[1] + edges[3])
    if landscape:
        width, height = long_edge, round(long_edge / 1.595)
    else:
        width, height = round(long_edge / 1.595), long_edge
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, destination)
    warped = cv2.warpPerspective(image, matrix, (width, height))
    keypoints, descriptors = _template_features(name, warped, sift)
    regions = {}
    for region_name, region_quad in (patch_regions or {}).items():
        transformed = cv2.perspectiveTransform(
            order_quad(region_quad).reshape(-1, 1, 2), matrix
        ).reshape(4, 2)
        regions[region_name] = transformed.astype(np.float32)
    return Template(
        name=name,
        image=warped,
        keypoints=keypoints,
        descriptors=descriptors,
        source_filename=source_filename,
        scene=scene,
        regions=regions,
    )


def save_template_pack(path: Path, templates: Sequence[Template]) -> None:
    """Save portable card images and patch geometry; no pickle is required to load."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = [
        {
            "name": template.name,
            "source_filename": template.source_filename,
            "scene": template.scene,
            "regions": {name: quad.tolist() for name, quad in template.regions.items()},
        }
        for template in templates
    ]
    images = {f"image_{index}": template.image for index, template in enumerate(templates)}
    np.savez_compressed(path, metadata=np.array(json.dumps(metadata)), **images)


def load_template_pack(path: Path) -> List[Template]:
    """Load a template pack and recompute SIFT features in the local OpenCV version."""
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=12)
    templates = []
    with np.load(Path(path), allow_pickle=False) as pack:
        metadata = json.loads(str(pack["metadata"].item()))
        for index, item in enumerate(metadata):
            image = pack[f"image_{index}"]
            keypoints, descriptors = _template_features(item["name"], image, sift)
            templates.append(
                Template(
                    name=item["name"],
                    image=image,
                    keypoints=keypoints,
                    descriptors=descriptors,
                    source_filename=item.get("source_filename", ""),
                    scene=item.get("scene", ""),
                    regions={
                        name: np.asarray(quad, dtype=np.float32)
                        for name, quad in item.get("regions", {}).items()
                    },
                )
            )
    return templates


class OpenCVWhiBalDetector:
    """Match one or more clean card templates against a saved RGB photograph."""

    def __init__(
        self,
        templates: Sequence[Template],
        max_image_edge: int = 1600,
        ratio_test: float = 0.72,
        ransac_threshold: float = 6.0,
        min_good_matches: int = 10,
        min_inliers: int = 8,
        min_inlier_ratio: float = 0.20,
        max_reprojection_error: float = 8.0,
        min_template_coverage: float = 0.01,
    ) -> None:
        if not templates:
            raise ValueError("At least one WhiBal template is required")
        self.templates = list(templates)
        self.max_image_edge = max_image_edge
        self.ratio_test = ratio_test
        self.ransac_threshold = ransac_threshold
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.max_reprojection_error = max_reprojection_error
        self.min_template_coverage = min_template_coverage
        self.sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=12)
        self.matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5),  # FLANN_INDEX_KDTREE
            dict(checks=64),
        )

    def _sanity_reasons(
        self,
        quad: Quad,
        frame_shape: Tuple[int, int],
        coverage: float,
    ) -> List[str]:
        reasons: List[str] = []
        height, width = frame_shape
        frame_area = float(width * height)
        area = polygon_area(quad)
        contour = quad.reshape(-1, 1, 2).astype(np.float32)
        if not cv2.isContourConvex(contour):
            reasons.append("not_convex")
        fraction = area / frame_area if frame_area else 0.0
        if not 0.0002 <= fraction <= 0.50:
            reasons.append("frame_area")
        if (
            quad[:, 0].min() < -0.20 * width
            or quad[:, 0].max() > 1.20 * width
            or quad[:, 1].min() < -0.20 * height
            or quad[:, 1].max() > 1.20 * height
        ):
            reasons.append("outside_frame")
        edges = quad_edge_lengths(quad)
        if min(edges) < 8 or max(edges) / max(min(edges), 1.0) > 20:
            reasons.append("edge_geometry")
        opposite = [edges[0] / max(edges[2], 1.0), edges[1] / max(edges[3], 1.0)]
        if max(opposite) > 8 or min(opposite) < 1 / 8:
            reasons.append("perspective_geometry")
        if coverage < self.min_template_coverage:
            reasons.append("feature_coverage")
        return reasons

    def detect(self, image: np.ndarray) -> Detection:
        """Return the best candidate. ``quad`` uses the input image's pixel coordinates."""
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected an HxWx3 RGB image")
        original_height, original_width = image.shape[:2]
        scale = min(1.0, self.max_image_edge / max(original_height, original_width))
        if scale < 1.0:
            scene = cv2.resize(
                image,
                (round(original_width * scale), round(original_height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            scene = image
        grey = cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY)
        scene_keypoints, scene_descriptors = self.sift.detectAndCompute(grey, None)
        if scene_descriptors is None or len(scene_keypoints) < 4:
            return Detection(accepted=False, quad=None, reason="insufficient_scene_features")

        candidates: List[Detection] = []
        best_good_matches = 0
        for template in self.templates:
            try:
                pairs = self.matcher.knnMatch(template.descriptors, scene_descriptors, k=2)
            except cv2.error:
                continue
            good = [m for m, n in pairs if m.distance < self.ratio_test * n.distance]
            best_good_matches = max(best_good_matches, len(good))
            if len(good) < 4:
                continue
            source = np.float32(
                [template.keypoints[m.queryIdx].pt for m in good]
            ).reshape(-1, 1, 2)
            destination = np.float32(
                [scene_keypoints[m.trainIdx].pt for m in good]
            ).reshape(-1, 1, 2)
            matrix, inlier_mask = cv2.findHomography(
                source,
                destination,
                cv2.RANSAC,
                self.ransac_threshold,
            )
            if matrix is None or inlier_mask is None or not np.all(np.isfinite(matrix)):
                continue
            inlier_indices = inlier_mask.ravel().astype(bool)
            inliers = int(inlier_indices.sum())
            inlier_ratio = inliers / len(good)
            projected = cv2.perspectiveTransform(template.corners.reshape(-1, 1, 2), matrix)
            quad = projected.reshape(4, 2).astype(np.float32)
            if not np.all(np.isfinite(quad)):
                continue
            inlier_source = source[inlier_indices].reshape(-1, 2)
            inlier_destination = destination[inlier_indices].reshape(-1, 2)
            if len(inlier_source):
                replay = cv2.perspectiveTransform(inlier_source.reshape(-1, 1, 2), matrix)
                errors = np.linalg.norm(replay.reshape(-1, 2) - inlier_destination, axis=1)
                reprojection = float(np.median(errors))
                hull_area = polygon_area(cv2.convexHull(inlier_source.astype(np.float32)))
                coverage = hull_area / polygon_area(template.corners)
            else:
                reprojection = 0.0
                coverage = 0.0
            reasons = self._sanity_reasons(quad, grey.shape, coverage)
            if len(good) < self.min_good_matches:
                reasons.append("good_matches")
            if inliers < self.min_inliers:
                reasons.append("inliers")
            if inlier_ratio < self.min_inlier_ratio:
                reasons.append("inlier_ratio")
            if reprojection > self.max_reprojection_error:
                reasons.append("reprojection")
            score = inliers + 10 * inlier_ratio - min(reprojection, 20) / 4
            # Restore coordinates to the original, unscaled input photograph.
            original_quad = quad / scale
            candidates.append(
                Detection(
                    accepted=not reasons,
                    quad=original_quad,
                    template=template.name,
                    good_matches=len(good),
                    inliers=inliers,
                    inlier_ratio=float(inlier_ratio),
                    reprojection_error=reprojection,
                    template_coverage=float(coverage),
                    score=float(score),
                    reason="accepted" if not reasons else ",".join(reasons),
                )
            )
        if not candidates:
            return Detection(
                accepted=False,
                quad=None,
                good_matches=best_good_matches,
                reason="insufficient_matches" if best_good_matches < 4 else "no_homography",
            )
        # A geometrically valid candidate always beats a higher-scoring invalid one.
        return max(candidates, key=lambda candidate: (candidate.accepted, candidate.score))
