#!/usr/bin/env python3
"""Export reviewed workspace annotations into the public v1 dataset layout."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET_ROOT = HERE.parent
METHOD_ROOT = DATASET_ROOT.parent
DEFAULT_SOURCE = METHOD_ROOT / "group_review"
AUTHORITATIVE_BUNDLE = DATASET_ROOT / "annotations_only" / "badminton_court_annotations_v1.6_train_hard_cases_40_6_6.json"
LINE_CLASSES = {
    "baseline", "short_service", "doubles_long_service",
    "singles_sideline", "doubles_sideline", "centre_line",
}
CAMERA_POSITIONS = {
    "front_short_service", "rear_doubles_long_service", "left_sideline",
    "right_sideline", "baseline", "centre_line",
}


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def public_id(group_id: str) -> str:
    return "bct_" + hashlib.sha256(group_id.encode()).hexdigest()[:12]


def normalize(points, width: int, height: int):
    if len(points) < 2:
        raise ValueError("polyline has fewer than two points")
    result = []
    for x, y in points:
        nx = min(1.0, max(0.0, float(x) / (width - 1)))
        ny = min(1.0, max(0.0, float(y) / (height - 1)))
        result.append([round(nx, 8), round(ny, 8)])
    return result


def curve_midpoint(points):
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-9:
        return tuple(map(float, points[len(points) // 2]))
    target, travelled = .5 * total, 0.0
    for a, b, length in zip(points, points[1:], lengths):
        if travelled + length >= target:
            alpha = (target - travelled) / length
            return (float(a[0] + alpha * (b[0] - a[0])), float(a[1] + alpha * (b[1] - a[1])))
        travelled += length
    return tuple(map(float, points[-1]))


def canonicalize_source_boundaries(source: dict):
    instances = source.get("semantic_instances", [])
    mids = [curve_midpoint(x["geometry"]["centerline"]) for x in instances if len(x.get("geometry", {}).get("centerline", [])) >= 2]
    if len(mids) < 2:
        raise ValueError("cannot estimate the court-interior reference")
    reference = (statistics.median(x for x, _ in mids), statistics.median(y for _, y in mids))
    for instance in instances:
        geometry = instance.get("geometry", {})
        a, b = geometry.get("edge_a", []), geometry.get("edge_b", [])
        if len(a) < 2 or len(b) < 2:
            continue
        if instance.get("boundary_roles", {}).get("manual_override"):
            continue
        if math.dist(curve_midpoint(a), reference) > math.dist(curve_midpoint(b), reference):
            geometry["edge_a"], geometry["edge_b"] = b, a
    return reference


def authoritative_splits():
    bundle = json.loads(AUTHORITATIVE_BUNDLE.read_text(encoding="utf-8"))
    assignment = {sample["sample_id"]: sample["split"] for sample in bundle["samples"]}
    counts = {name: sum(value == name for value in assignment.values()) for name in ("train", "val", "test")}
    if counts != {"train": 40, "val": 6, "test": 6}:
        raise ValueError(f"authoritative split must be 40/6/6, got {counts}")
    return assignment, {
        "method": "camera-balanced-clean-test-selection",
        "seed": bundle["dataset"].get("split_seed", 20260821),
        "target_ratios": {"train": 40 / 52, "val": 6 / 52, "test": 6 / 52},
    }


def export_record(source_root: Path, output: Path, source: dict, copy_images: bool,
                  split_assignment: dict[str, str] | None):
    if source.get("review", {}).get("status") not in {"approved", "geometry_validated"}:
        raise ValueError("review is not approved")
    camera_position = source.get("camera_position")
    if camera_position not in CAMERA_POSITIONS:
        raise ValueError("required camera_position is missing or invalid")
    width, height = map(int, source["orientation"]["oriented_size_wh"])
    interior_reference = canonicalize_source_boundaries(source)
    sample_id = public_id(source["group_id"])
    source_image = source_root / "oriented" / f"{source['group_id']}.jpg"
    if not source_image.is_file():
        raise ValueError("oriented image is missing")
    image_name = f"{sample_id}.jpg"
    image_target = output / "images" / image_name
    if copy_images:
        image_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, image_target)
    instances = []
    for number, instance in enumerate(source.get("semantic_instances", []), 1):
        category = instance.get("class_id")
        geometry = instance.get("geometry", {})
        if category not in LINE_CLASSES:
            raise ValueError(f"unknown category: {category}")
        instances.append({
            "instance_id": f"line_{number:03d}",
            "category_id": category,
            "boundary_order_source": "human_override" if instance.get("boundary_roles", {}).get("manual_override") else "automatic_interior_reference",
            "geometry": {
                "centerline": normalize(geometry.get("centerline", []), width, height),
                "inner_boundary": normalize(geometry.get("edge_a", []), width, height),
                "outer_boundary": normalize(geometry.get("edge_b", []), width, height),
            },
        })
    if not instances:
        raise ValueError("no line instances")
    annotation = {
        "schema_version": "badminton-court-topology-1.1",
        "sample_id": sample_id,
        "image": {"file_name": f"images/{image_name}", "width": width, "height": height, "sha256": sha256_file(source_image)},
        "capture_group": {"id": sample_id, "camera_position": camera_position},
        "coordinate_system": {"name": "normalized_xy", "origin": "top_left", "x_direction": "right", "y_direction": "down", "range": [0.0, 1.0]},
        "boundary_convention": {
            "inner": "faces_court_or_rule_region_interior",
            "outer": "faces_court_or_rule_region_exterior",
            "ordering_method": "distance_to_multiline_interior_reference_v1",
            "interior_reference": normalize([interior_reference, interior_reference], width, height)[0],
        },
        "line_instances": instances,
        "quality": {"review_status": "approved", "geometry_authority": "human_accepted", "boundary_order": "inner_then_outer"},
    }
    annotation_name = f"annotations/{sample_id}.json"
    dump_json(output / annotation_name, annotation)
    return {
        "sample_id": sample_id,
        "image": annotation["image"]["file_name"],
        "annotation": annotation_name,
        "capture_group_id": sample_id,
        "camera_position": camera_position,
        "line_instance_count": len(instances),
        "split": split_assignment[sample_id] if split_assignment is not None else "unassigned",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DATASET_ROOT / "release")
    parser.add_argument("--assign-splits", action="store_true",
                        help="apply the authoritative group-disjoint 40/6/6 annotations-only split")
    parser.add_argument("--no-copy-images", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    protected = {Path("/").resolve(), Path.home().resolve(), args.source.resolve(), METHOD_ROOT.resolve(), DATASET_ROOT.resolve()}
    if output in protected:
        raise SystemExit(f"refusing unsafe output directory: {output}")
    if output.exists():
        marker = output / ".bct_release"
        if any(output.iterdir()) and not marker.exists():
            raise SystemExit(f"refusing to replace an unmarked directory: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / ".bct_release").write_text("generated by export_dataset.py\n", encoding="utf-8")
    shutil.copy2(DATASET_ROOT / "taxonomy.json", output / "taxonomy.json")
    (output / "schema").mkdir()
    shutil.copy2(DATASET_ROOT / "schema" / "annotation.schema.json", output / "schema" / "annotation.schema.json")
    split_assignment, split_policy = authoritative_splits()
    manifest, excluded = [], []
    for path in sorted((args.source / "annotations").glob("*.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        try:
            manifest.append(export_record(args.source, output, source, not args.no_copy_images,
                                          split_assignment if args.assign_splits else None))
        except ValueError as exc:
            excluded.append({"workspace_record": path.name, "reason": str(exc)})
    manifest.sort(key=lambda row: row["sample_id"])
    (output / "manifest.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest), encoding="utf-8")
    for split in ("train", "val", "test", "unassigned"):
        ids = [row["sample_id"] for row in manifest if row["split"] == split]
        target = output / "splits" / f"{split}.txt"
        target.parent.mkdir(exist_ok=True)
        target.write_text("".join(x + "\n" for x in ids), encoding="utf-8")
    dump_json(output / "dataset.json", {
        "name": "Badminton Court Topology Dataset",
        "version": "1.6.0",
        "annotation_schema": "badminton-court-topology-1.1",
        "split_policy": {
            "unit": "capture_group",
            "status": "frozen" if args.assign_splits else "unassigned",
            "method": split_policy["method"] if args.assign_splits else None,
            "seed": split_policy["seed"] if args.assign_splits else None,
            "ratios": split_policy["target_ratios"] if args.assign_splits else None,
            "authoritative_source": "annotations_only/badminton_court_annotations_v1.6_train_hard_cases_40_6_6.json" if args.assign_splits else None,
        },
        "sample_count": len(manifest),
        "excluded_workspace_record_count": len(excluded),
        "split_counts": {name: sum(row["split"] == name for row in manifest) for name in ("train", "val", "test")},
    })
    reasons = {}
    for item in excluded:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    dump_json(output / "export_report.json", {
        "exported_count": len(manifest),
        "excluded_count": len(excluded),
        "excluded_by_reason": reasons,
    })
    print(f"exported={len(manifest)} excluded={len(excluded)} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
