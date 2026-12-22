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
"""Benchmark the no-training OpenCV WhiBal locator against existing annotations.

Templates are selected from a small number of capture scenes. Every photo from
those scenes is excluded from scoring, preventing same-scene template leakage.

Usage:
    .venv/bin/python experiments/whibal_baseline.py --limit 12
    .venv/bin/python experiments/whibal_baseline.py
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, OUT, ROOT  # noqa: E402
from pipeline.parse_filename import parse_filename  # noqa: E402
from pipeline.whibal_opencv import (  # noqa: E402
    OpenCVWhiBalDetector,
    make_template,
    order_quad,
    quad_edge_lengths,
    quad_iou,
    save_template_pack,
)
from pipeline.whibal_extract import (  # noqa: E402
    PATCH_NAMES,
    delta_e00,
    extract_card,
    measure_polygon,
)


def load_rgb(relative_path: str) -> np.ndarray:
    with Image.open(ROOT / relative_path) as image:
        return np.asarray(image.convert("RGB"))


def scene_key(filename: str, row: dict) -> str:
    date = (row.get("timestamp") or "")[:10]
    return f"{row.get('id') or parse_filename(filename).get('id') or 'unknown'}|{date or 'unknown'}"


def stable_score(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_templates(entries, count, sift):
    """Select high-quality, near-frontal cards from distinct capture scenes."""
    best_by_scene = {}
    for entry in entries:
        if entry["quad"] is None or entry["patches"] is None:
            continue
        quad = order_quad(entry["quad"])
        edges = quad_edge_lengths(quad)
        ratios = [
            min(edges[0], edges[2]) / max(edges[0], edges[2]),
            min(edges[1], edges[3]) / max(edges[1], edges[3]),
        ]
        quality = sum(ratios) / 2 + min(max(edges) / 1200, 1) * 0.15
        scene = entry["scene"]
        if scene not in best_by_scene or quality > best_by_scene[scene][0]:
            best_by_scene[scene] = (quality, entry)

    ranked = sorted(
        best_by_scene.values(),
        key=lambda item: (-item[0], stable_score(item[1]["filename"])),
    )
    templates = []
    # Try high-quality candidates in order; SIFT feature count breaks ties across
    # scenes but a scene never contributes more than one template.
    feature_candidates = []
    for quality, entry in ranked[: max(count * 8, count)]:
        try:
            template = make_template(
                name=f"template_{len(feature_candidates) + 1}",
                image=load_rgb(entry["row"]["display_path"]),
                card_quad=entry["quad"],
                sift=sift,
                source_filename=entry["filename"],
                scene=entry["scene"],
                patch_regions=entry["patches"],
            )
        except (ValueError, cv2.error):
            continue
        feature_candidates.append((quality + min(len(template.keypoints) / 3000, 0.25), template))
        if len(feature_candidates) >= max(count * 4, count):
            break
    feature_candidates.sort(key=lambda item: -item[0])
    for index, (_, template) in enumerate(feature_candidates[:count], start=1):
        template.name = f"template_{index}"
        templates.append(template)
    if len(templates) < count:
        raise RuntimeError(f"Only {len(templates)} usable templates could be constructed")
    return templates


def draw_overlay(entry, detection, iou, destination, max_edge=1000):
    image = Image.fromarray(load_rgb(entry["row"]["display_path"])).convert("RGB")
    scale = min(1.0, max_edge / max(image.size))
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    draw = ImageDraw.Draw(image)
    if entry["quad"] is not None:
        truth = [(float(x * scale), float(y * scale)) for x, y in entry["quad"]]
        draw.line(truth + [truth[0]], fill="#ff00ff", width=4)
    if detection.quad is not None:
        predicted = [(float(x * scale), float(y * scale)) for x, y in detection.quad]
        colour = "#00dd55" if detection.accepted else "#ff9900"
        draw.line(predicted + [predicted[0]], fill=colour, width=4)
    label = (
        f"accepted={detection.accepted}  IoU={iou:.3f}  "
        f"matches={detection.good_matches}  inliers={detection.inliers}\n"
        f"{detection.reason}"
    )
    draw.rectangle((0, 0, min(image.width, 650), 40), fill="#000000")
    draw.text((8, 6), label, fill="#ffffff")
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=88)


def metrics(rows, complete):
    positives = [row for row in rows if row["kind"] == "positive"]
    negatives = [row for row in rows if row["kind"] == "negative"]
    accepted_positives = [row for row in positives if row["accepted"]]
    correct = [row for row in positives if row["accepted"] and row["iou"] >= 0.5]
    strict = [row for row in positives if row["accepted"] and row["iou"] >= 0.75]
    false_positives = [row for row in negatives if row["accepted"]]
    accepted_ious = [row["iou"] for row in accepted_positives]
    result = {
        "complete_dataset": complete,
        "scored_photos": len(rows),
        "positive_photos": len(positives),
        "negative_photos": len(negatives),
        "accepted_positives": len(accepted_positives),
        "correct_localizations_iou_0_50": len(correct),
        "strict_localizations_iou_0_75": len(strict),
        "false_positive_no_card_photos": len(false_positives),
        "recall_iou_0_50": len(correct) / len(positives) if positives else None,
        "strict_recall_iou_0_75": len(strict) / len(positives) if positives else None,
        "no_card_acceptance_rate": len(false_positives) / len(negatives) if negatives else None,
        "median_iou_accepted_positives": float(np.median(accepted_ious)) if accepted_ious else None,
        "rejection_reasons_positives": dict(
            Counter(row["reason"] for row in positives if not row["accepted"])
        ),
        "by_device": {},
    }
    devices = sorted({row["device"] for row in rows})
    for device in devices:
        device_rows = [row for row in rows if row["device"] == device]
        device_positives = [row for row in device_rows if row["kind"] == "positive"]
        device_negatives = [row for row in device_rows if row["kind"] == "negative"]
        device_correct = [row for row in device_positives if row["accepted"] and row["iou"] >= 0.5]
        result["by_device"][device] = {
            "positives": len(device_positives),
            "correct_iou_0_50": len(device_correct),
            "recall_iou_0_50": len(device_correct) / len(device_positives) if device_positives else None,
            "negatives": len(device_negatives),
            "false_positives": sum(row["accepted"] for row in device_negatives),
        }
    return result


def color_metrics(rows):
    result = {}
    for patch in PATCH_NAMES:
        selected = [row for row in rows if row["patch"] == patch]
        errors = np.array([row["delta_e00_vs_manual"] for row in selected], dtype=float)
        result[patch] = {
            "photos": len(selected),
            "median_delta_e00_vs_manual": float(np.median(errors)) if len(errors) else None,
            "p90_delta_e00_vs_manual": float(np.percentile(errors, 90)) if len(errors) else None,
            "max_delta_e00_vs_manual": float(errors.max()) if len(errors) else None,
            "within_2_delta_e00": float(np.mean(errors <= 2)) if len(errors) else None,
            "within_5_delta_e00": float(np.mean(errors <= 5)) if len(errors) else None,
            "highlight_clipping_photos": sum(row["auto_highlight_fraction"] > 0.02 for row in selected),
            "shadow_clipping_photos": sum(row["auto_shadow_fraction"] > 0.02 for row in selected),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", type=int, default=3, help="number of distinct template scenes")
    parser.add_argument("--limit", type=int, default=0, help="evaluate a deterministic subset for smoke testing")
    parser.add_argument("--max-image-edge", type=int, default=1600)
    parser.add_argument("--ratio-test", type=float, default=0.72)
    parser.add_argument("--output", type=Path, default=OUT / "whibal_baseline")
    parser.add_argument("--no-overlays", action="store_true")
    args = parser.parse_args()

    started = time.time()
    annotations = json.loads((DATA / "annotations.json").read_text())
    manifest_rows = list(csv.DictReader((DATA / "manifest.csv").open()))
    manifest = {row["filename"]: row for row in manifest_rows}
    entries = []
    for filename, annotation in annotations.items():
        row = manifest.get(filename)
        if not row or not row.get("display_path"):
            continue
        rois = annotation.get("rois", {})
        full = rois.get("WhiBal (Full)")
        has_card = "WhiBal" in parse_filename(filename)["cards"]
        patches = {}
        for patch_name, roi_name in (
            ("gray", "WhiBal (Gray)"),
            ("black", "WhiBal (Black)"),
            ("white", "WhiBal (White)"),
        ):
            roi = rois.get(roi_name)
            if roi and len(roi.get("pts", [])) == 4:
                patches[patch_name] = np.array(
                    [[point["x"], point["y"]] for point in roi["pts"]], dtype=np.float32
                )
        if full:
            quad = np.array([[point["x"], point["y"]] for point in full["pts"]], dtype=np.float32)
            if len(quad) != 4 or polygon_area_safe(quad) <= 0:
                continue
            kind = "positive"
        elif not has_card:
            quad = None
            kind = "negative"
        else:
            continue  # Card expected but no whole-card outline: cannot score localization.
        entries.append(
            {
                "filename": filename,
                "row": row,
                "scene": scene_key(filename, row),
                "quad": quad,
                "kind": kind,
                "patches": patches if len(patches) == 3 else None,
            }
        )

    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02, edgeThreshold=12)
    print(f"Preparing {args.templates} templates from {len(entries)} scoreable entries...", flush=True)
    templates = select_templates(entries, args.templates, sift)
    excluded_scenes = {template.scene for template in templates}
    args.output.mkdir(parents=True, exist_ok=True)
    for template in templates:
        Image.fromarray(template.image).save(args.output / f"{template.name}.png")
        print(f"  {template.name}: {template.source_filename} ({len(template.keypoints)} features)", flush=True)
    save_template_pack(args.output / "templates.npz", templates)

    # Exclude positive photos from template scenes to prevent same-scene leakage.
    # Card-free photos remain scoreable even in those scenes: they contain no card
    # that could have been incorporated into a template.
    evaluation = [
        entry for entry in entries
        if entry["kind"] == "negative" or entry["scene"] not in excluded_scenes
    ]
    evaluation.sort(key=lambda entry: stable_score(entry["filename"]))
    complete = not args.limit
    if args.limit:
        evaluation = evaluation[: args.limit]
    detector = OpenCVWhiBalDetector(
        templates,
        max_image_edge=args.max_image_edge,
        ratio_test=args.ratio_test,
    )

    rows = []
    color_rows = []
    detections = {}
    templates_by_name = {template.name: template for template in templates}
    for index, entry in enumerate(evaluation, start=1):
        image = load_rgb(entry["row"]["display_path"])
        detection = detector.detect(image)
        detections[entry["filename"]] = detection
        iou = quad_iou(entry["quad"], detection.quad) if entry["quad"] is not None and detection.quad is not None else 0.0
        color_error = ""
        if detection.accepted and entry["patches"] is not None:
            try:
                extraction = extract_card(image, templates_by_name[detection.template], detection)
                for patch_name in PATCH_NAMES:
                    automatic = extraction.patches[patch_name]
                    manual = measure_polygon(image, entry["patches"][patch_name], name=patch_name)
                    auto_rgb = automatic.median_srgb
                    manual_rgb = manual.median_srgb
                    color_rows.append(
                        {
                            "filename": entry["filename"],
                            "scene": entry["scene"],
                            "device": entry["row"].get("device") or "unknown",
                            "patch": patch_name,
                            "auto_r": auto_rgb[0],
                            "auto_g": auto_rgb[1],
                            "auto_b": auto_rgb[2],
                            "manual_r": manual_rgb[0],
                            "manual_g": manual_rgb[1],
                            "manual_b": manual_rgb[2],
                            "delta_e00_vs_manual": delta_e00(auto_rgb, manual_rgb),
                            "auto_highlight_fraction": automatic.highlight_fraction,
                            "auto_shadow_fraction": automatic.shadow_fraction,
                            "auto_luminance_spread": automatic.luminance_p90 - automatic.luminance_p10,
                            "auto_warnings": ";".join(automatic.warnings),
                        }
                    )
            except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
                color_error = str(error)
        rows.append(
            {
                "filename": entry["filename"],
                "scene": entry["scene"],
                "kind": entry["kind"],
                "device": entry["row"].get("device") or "unknown",
                "accepted": detection.accepted,
                "iou": iou,
                "correct_iou_0_50": entry["kind"] == "positive" and detection.accepted and iou >= 0.5,
                "template": detection.template,
                "good_matches": detection.good_matches,
                "inliers": detection.inliers,
                "inlier_ratio": detection.inlier_ratio,
                "reprojection_error": detection.reprojection_error,
                "template_coverage": detection.template_coverage,
                "reason": detection.reason,
                "color_error": color_error,
            }
        )
        if index % 10 == 0 or index == len(evaluation):
            print(f"  evaluated {index}/{len(evaluation)} photos", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["filename"]
    with (args.output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    color_fieldnames = [
        "filename", "scene", "device", "patch",
        "auto_r", "auto_g", "auto_b", "manual_r", "manual_g", "manual_b",
        "delta_e00_vs_manual", "auto_highlight_fraction", "auto_shadow_fraction",
        "auto_luminance_spread", "auto_warnings",
    ]
    with (args.output / "color_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=color_fieldnames)
        writer.writeheader()
        writer.writerows(color_rows)
    summary = metrics(rows, complete)
    summary["color_extraction"] = color_metrics(color_rows)
    summary["color_extraction_errors"] = sum(bool(row["color_error"]) for row in rows)
    summary["template_sources"] = [
        {
            "name": template.name,
            "filename": template.source_filename,
            "scene": template.scene,
            "features": len(template.keypoints),
        }
        for template in templates
    ]
    summary["excluded_template_scenes"] = sorted(excluded_scenes)
    summary["configuration"] = {
        "max_image_edge": args.max_image_edge,
        "ratio_test": args.ratio_test,
        "ransac_threshold": detector.ransac_threshold,
        "min_good_matches": detector.min_good_matches,
        "min_inliers": detector.min_inliers,
        "min_inlier_ratio": detector.min_inlier_ratio,
        "max_reprojection_error": detector.max_reprojection_error,
        "min_template_coverage": detector.min_template_coverage,
        "runtime_seconds": round(time.time() - started, 2),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if not args.no_overlays:
        problem_rows = [
            row
            for row in rows
            if (row["kind"] == "negative" and row["accepted"])
            or (row["kind"] == "positive" and (not row["accepted"] or row["iou"] < 0.75))
        ]
        # Preserve all false positives and wrong localizations; cap rejected misses.
        false_or_wrong = [row for row in problem_rows if row["accepted"]]
        misses = [row for row in problem_rows if not row["accepted"]][:30]
        by_filename = {entry["filename"]: entry for entry in evaluation}
        for row in false_or_wrong + misses:
            token = hashlib.md5(row["filename"].encode("utf-8")).hexdigest()[:10]
            draw_overlay(
                by_filename[row["filename"]],
                detections[row["filename"]],
                row["iou"],
                args.output / "overlays" / f"{token}.jpg",
            )

    print(json.dumps(summary, indent=2), flush=True)
    print(f"Wrote {args.output / 'summary.json'} and results.csv", flush=True)


def polygon_area_safe(quad):
    return abs(float(cv2.contourArea(np.asarray(quad, dtype=np.float32).reshape(-1, 1, 2))))


if __name__ == "__main__":
    main()
