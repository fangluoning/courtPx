#!/usr/bin/env python3
"""Create one image-free JSON containing every reviewed group annotation."""
from __future__ import annotations

import argparse
import copy
import collections
import hashlib
import json
from pathlib import Path

from export_dataset import (
    CAMERA_POSITIONS,
    DATASET_ROOT,
    DEFAULT_SOURCE,
    LINE_CLASSES,
    canonicalize_source_boundaries,
    public_id,
    sha256_file,
)

DEFAULT_OUTPUT = DATASET_ROOT / "annotations_only" / "badminton_court_annotations_v1.1.json"
SPLIT_SEED = "bct-annotations-v1.1-2026"


def normalize_any(points, width: int, height: int):
    return [
        [round(min(1.0, max(0.0, float(x) / (width - 1))), 8),
         round(min(1.0, max(0.0, float(y) / (height - 1))), 8)]
        for x, y in points
    ]


def export_sample(source_root: Path, raw: dict):
    source = copy.deepcopy(raw)
    if source.get("review", {}).get("status") not in {"approved", "geometry_validated"}:
        raise ValueError("group is not approved")
    camera_position = source.get("camera_position")
    if camera_position not in CAMERA_POSITIONS:
        raise ValueError("camera_position is missing or invalid")
    width, height = map(int, source["orientation"]["oriented_size_wh"])
    interior_reference = canonicalize_source_boundaries(source)
    sample_id = public_id(source["group_id"])
    image_path = source_root / "oriented" / f"{source['group_id']}.jpg"
    lines = []
    for number, instance in enumerate(source.get("semantic_instances", []), 1):
        category = instance.get("class_id")
        if category not in LINE_CLASSES:
            raise ValueError(f"unknown line category: {category}")
        geometry = instance.get("geometry", {})
        lengths = {key: len(geometry.get(key, [])) for key in ("centerline", "edge_a", "edge_b")}
        complete = all(length >= 2 for length in lengths.values())
        lines.append({
            "instance_id": f"line_{number:03d}",
            "category_id": category,
            "geometry_status": "full_boundaries" if complete else "incomplete_boundaries",
            "boundary_order_source": "human_override" if instance.get("boundary_roles", {}).get("manual_override") else "automatic_interior_reference",
            "geometry": {
                "centerline": normalize_any(geometry.get("centerline", []), width, height),
                "inner_boundary": normalize_any(geometry.get("edge_a", []), width, height),
                "outer_boundary": normalize_any(geometry.get("edge_b", []), width, height),
            },
        })
    return {
        "sample_id": sample_id,
        "source": {
            "collection": "katowice",
            "group_id": source["group_id"],
            "annotation_scope": "fixed_camera_capture_group",
            "original_size_wh": source["orientation"]["original_size_wh"],
            "orientation_to_annotation": source["orientation"]["operation"],
            "T_original_to_annotation_px": source["orientation"]["T_original_to_oriented"]
        },
        "image": {"id": sample_id, "width": width, "height": height, "sha256": sha256_file(image_path)},
        "capture_group": {"id": sample_id, "camera_position": camera_position},
        "boundary_convention": {
            "inner": "faces_court_or_rule_region_interior",
            "outer": "faces_court_or_rule_region_exterior",
            "ordering_method": "human_override_or_distance_to_multiline_interior_reference_v1",
            "interior_reference": normalize_any([interior_reference], width, height)[0],
        },
        "line_instances": lines,
    }


def assign_group_stratified_splits(samples):
    """Freeze deterministic splits without ever separating a capture group."""
    by_camera = collections.defaultdict(list)
    for sample in samples:
        score = hashlib.sha256(f"{SPLIT_SEED}:{sample['sample_id']}".encode()).hexdigest()
        by_camera[sample["capture_group"]["camera_position"]].append((score, sample))
    for members in by_camera.values():
        members.sort(key=lambda item: item[0])
        count = len(members)
        if count >= 5:
            test_count = max(1, round(.10 * count))
            val_count = max(1, round(.10 * count))
        elif count >= 3:
            test_count, val_count = 0, 1
        else:
            test_count = val_count = 0
        for index, (_, sample) in enumerate(members):
            sample["split"] = "test" if index < test_count else ("val" if index < test_count + val_count else "train")


def validate_bundle(bundle: dict) -> None:
    samples = bundle.get("samples", [])
    if len(samples) != bundle["summary"]["capture_group_count"]:
        raise ValueError("capture group count mismatch")
    sample_ids = [sample["sample_id"] for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample id")
    source_group_ids = [sample.get("source", {}).get("group_id") for sample in samples]
    if any(not group_id or not group_id.startswith("set_katowice_") for group_id in source_group_ids):
        raise ValueError("missing or invalid source group id")
    if len(source_group_ids) != len(set(source_group_ids)):
        raise ValueError("duplicate source group id")
    for sample in samples:
        source = sample["source"]
        if len(source.get("original_size_wh", [])) != 2 or source.get("orientation_to_annotation") not in {"rotate_90_clockwise", "identity"}:
            raise ValueError(f"invalid source orientation: {sample['sample_id']}")
        matrix = source.get("T_original_to_annotation_px", [])
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError(f"invalid source transform: {sample['sample_id']}")
    line_count = 0
    incomplete = 0
    observed_splits = collections.Counter()
    for sample in samples:
        if sample.get("split") not in {"train", "val", "test"}:
            raise ValueError(f"invalid split: {sample['sample_id']}")
        observed_splits[sample["split"]] += 1
        if sample["capture_group"]["camera_position"] not in CAMERA_POSITIONS:
            raise ValueError(f"invalid camera position: {sample['sample_id']}")
        for line in sample["line_instances"]:
            line_count += 1
            if line["category_id"] not in LINE_CLASSES:
                raise ValueError(f"invalid line category: {sample['sample_id']}")
            if line["geometry_status"] != "full_boundaries":
                incomplete += 1
            for points in line["geometry"].values():
                if any(len(point) != 2 or not all(0 <= value <= 1 for value in point) for point in points):
                    raise ValueError(f"invalid normalized coordinate: {sample['sample_id']}")
    if line_count != bundle["summary"]["line_instance_count"] or incomplete != bundle["summary"]["incomplete_line_count"]:
        raise ValueError("line summary mismatch")
    if dict(sorted(observed_splits.items())) != bundle["summary"]["split_counts"]:
        raise ValueError("split summary mismatch")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    records = []
    for path in sorted((args.source / "annotations").glob("*.json")):
        records.append(export_sample(args.source, json.loads(path.read_text(encoding="utf-8"))))
    records.sort(key=lambda sample: sample["sample_id"])
    assign_group_stratified_splits(records)
    lines = [line for sample in records for line in sample["line_instances"]]
    taxonomy = json.loads((DATASET_ROOT / "taxonomy.json").read_text(encoding="utf-8"))
    bundle = {
        "schema_version": "badminton-court-annotations-bundle-1.1",
        "dataset": {
            "name": "Badminton Court Topology Annotations",
            "version": "1.1.0",
            "content": "annotations_only",
            "split_policy": {
                "unit": "capture_group",
                "method": "deterministic_camera_stratified_sha256",
                "seed": SPLIT_SEED,
                "target_ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
            },
        },
        "coordinate_system": {"name": "normalized_xy", "origin": "top_left", "x_direction": "right", "y_direction": "down", "range": [0.0, 1.0]},
        "taxonomy": taxonomy,
        "summary": {
            "capture_group_count": len(records),
            "line_instance_count": len(lines),
            "full_boundary_line_count": sum(line["geometry_status"] == "full_boundaries" for line in lines),
            "incomplete_line_count": sum(line["geometry_status"] != "full_boundaries" for line in lines),
            "split_counts": dict(sorted(collections.Counter(sample["split"] for sample in records).items())),
        },
        "samples": records,
    }
    validate_bundle(bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"VALID groups={len(records)} lines={len(lines)} incomplete={bundle['summary']['incomplete_line_count']}")
    print(f"output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
