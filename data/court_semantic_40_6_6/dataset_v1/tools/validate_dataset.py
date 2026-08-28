#!/usr/bin/env python3
"""Dependency-free integrity validator for a released dataset directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

LINE_CLASSES = {"baseline", "short_service", "doubles_long_service", "singles_sideline", "doubles_sideline", "centre_line"}
CAMERA_POSITIONS = {"front_short_service", "rear_doubles_long_service", "left_sideline", "right_sideline", "baseline", "centre_line"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes())
    return digest.hexdigest()


def curve_midpoint(points):
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 1e-12:
        return points[len(points) // 2]
    target, travelled = .5 * total, 0.0
    for a, b, length in zip(points, points[1:], lengths):
        if travelled + length >= target:
            alpha = (target - travelled) / length
            return [a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1])]
        travelled += length
    return points[-1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args()
    root = args.dataset.resolve()
    errors = []
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ids, split_ids = set(), set()
    for row in rows:
        sid = row["sample_id"]
        if sid in ids: errors.append(f"duplicate sample_id: {sid}")
        ids.add(sid)
        if Path(row["annotation"]).is_absolute() or Path(row["image"]).is_absolute(): errors.append(f"absolute path in manifest: {sid}")
        ann = json.loads((root / row["annotation"]).read_text(encoding="utf-8"))
        if ann.get("sample_id") != sid: errors.append(f"sample id mismatch: {sid}")
        if ann.get("schema_version") != "badminton-court-topology-1.1": errors.append(f"schema version: {sid}")
        if ann.get("capture_group", {}).get("camera_position") not in CAMERA_POSITIONS: errors.append(f"camera position: {sid}")
        if ann.get("quality") != {"review_status": "approved", "geometry_authority": "human_accepted", "boundary_order": "inner_then_outer"}: errors.append(f"quality: {sid}")
        convention = ann.get("boundary_convention", {})
        reference = convention.get("interior_reference", [])
        if convention.get("ordering_method") != "distance_to_multiline_interior_reference_v1" or len(reference) != 2:
            errors.append(f"boundary convention: {sid}")
        seen_instances = set()
        for instance in ann.get("line_instances", []):
            iid = instance.get("instance_id")
            if iid in seen_instances: errors.append(f"duplicate instance: {sid}/{iid}")
            seen_instances.add(iid)
            if instance.get("category_id") not in LINE_CLASSES: errors.append(f"category: {sid}/{iid}")
            order_source = instance.get("boundary_order_source")
            if order_source not in {"automatic_interior_reference", "human_override"}: errors.append(f"boundary order source: {sid}/{iid}")
            for name in ("centerline", "inner_boundary", "outer_boundary"):
                points = instance.get("geometry", {}).get(name, [])
                if len(points) < 2: errors.append(f"short geometry: {sid}/{iid}/{name}")
                if any(len(p) != 2 or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in p) for p in points): errors.append(f"invalid normalized point: {sid}/{iid}/{name}")
            geometry = instance.get("geometry", {})
            if order_source != "human_override" and len(reference) == 2 and all(len(geometry.get(x, [])) >= 2 for x in ("inner_boundary", "outer_boundary")):
                inner_mid = curve_midpoint(geometry["inner_boundary"])
                outer_mid = curve_midpoint(geometry["outer_boundary"])
                if math.dist(inner_mid, reference) > math.dist(outer_mid, reference) + 1e-5:
                    errors.append(f"reversed inner/outer boundary: {sid}/{iid}")
        image = root / ann["image"]["file_name"]
        if image.exists():
            if sha256_file(image) != ann["image"]["sha256"]: errors.append(f"image checksum: {sid}")
        elif not args.allow_missing_images: errors.append(f"missing image: {sid}")
    for split in ("train", "val", "test", "unassigned"):
        for sid in (root / "splits" / f"{split}.txt").read_text().split():
            if sid in split_ids: errors.append(f"capture-group leakage/duplicate split: {sid}")
            split_ids.add(sid)
            row = next((x for x in rows if x["sample_id"] == sid), None)
            if row is None or row["split"] != split: errors.append(f"split mismatch: {sid}")
    if split_ids != ids: errors.append(f"split coverage differs: manifest={len(ids)} split_files={len(split_ids)}")
    if errors:
        print("INVALID")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"VALID samples={len(ids)} capture_groups={len(ids)} instances={sum(x['line_instance_count'] for x in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
