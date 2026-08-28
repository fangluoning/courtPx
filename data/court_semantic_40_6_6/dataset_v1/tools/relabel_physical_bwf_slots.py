#!/usr/bin/env python3
"""Create a physical-BWF semantic bundle without changing the frozen 41/6/5 split."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.1.json"
DEFAULT_OUTPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.2_physical_bwf.json"


FIVE_FAMILY = {"doubles_sideline", "singles_sideline", "centre_line"}
CROSSING_FAMILY = {"baseline", "doubles_long_service", "short_service"}


def line_equation(points):
    points = np.asarray(points, dtype=np.float64)
    line = np.cross(np.r_[points[0], 1.0], np.r_[points[-1], 1.0])
    return line / max(np.linalg.norm(line[:2]), 1e-9)


def intersection(first, second):
    point = np.cross(first, second)
    if abs(point[2]) < 1e-9:
        raise ValueError("parallel families do not intersect finitely")
    return point[:2] / point[2]


def curve_distance(first, second):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    return float(np.median(np.sqrt(((first[:, None] - second[None]) ** 2).sum(2)).min(1)))


def relabel_transposed_five_family(instances):
    family = [row for row in instances if row["category_id"] in FIVE_FAMILY]
    crossing = [row for row in instances if row["category_id"] in CROSSING_FAMILY]
    if len(family) != 5 or len(crossing) not in (1, 2):
        return False
    reference = np.asarray(crossing[0]["geometry"]["centerline"], dtype=np.float64)
    reference_line = line_equation(reference)
    direction = reference[-1] - reference[0]
    ordered = []
    for row in family:
        point = intersection(reference_line, line_equation(row["geometry"]["centerline"]))
        parameter = float((point - reference[0]) @ direction / max(direction @ direction, 1e-9))
        ordered.append((parameter, row))
    ordered.sort(key=lambda pair: pair[0])
    for (_, row), category in zip(ordered, (
        "baseline", "doubles_long_service", "short_service",
        "doubles_long_service", "baseline",
    )):
        row["legacy_category_id"] = row["category_id"]
        row["category_id"] = category

    if len(crossing) == 1:
        crossing[0]["legacy_category_id"] = crossing[0]["category_id"]
        crossing[0]["category_id"] = "centre_line"
    else:
        baseline = np.asarray(ordered[0][1]["geometry"]["centerline"], dtype=np.float64)
        baseline_line = line_equation(baseline)
        scores = []
        for row in crossing:
            point = intersection(baseline_line, line_equation(row["geometry"]["centerline"]))
            scores.append(min(np.linalg.norm(point - baseline[0]),
                              np.linalg.norm(point - baseline[-1])) /
                          max(np.linalg.norm(baseline[-1] - baseline[0]), 1e-9))
        doubles_index = int(np.argmin(scores))
        for index, row in enumerate(crossing):
            row["legacy_category_id"] = row["category_id"]
            row["category_id"] = "doubles_sideline" if index == doubles_index else "centre_line"
    return True


def reorder_boundaries(instances):
    by_category = {}
    for row in instances:
        by_category.setdefault(row["category_id"], []).append(row)
    for row in instances:
        category = row["category_id"]
        if category == "baseline":
            neighbours = by_category.get("doubles_long_service", [])
            inner_is_nearer = True
        elif category == "doubles_sideline":
            neighbours = by_category.get("singles_sideline", []) or by_category.get("centre_line", [])
            inner_is_nearer = True
        elif category == "singles_sideline":
            neighbours = by_category.get("doubles_sideline", [])
            inner_is_nearer = False
        else:
            continue
        if not neighbours:
            continue
        geometry = row["geometry"]
        neighbour_points = np.vstack([np.asarray(item["geometry"]["centerline"]) for item in neighbours])
        inner = geometry["inner_boundary"]
        outer = geometry["outer_boundary"]
        distance_inner = curve_distance(inner, neighbour_points)
        distance_outer = curve_distance(outer, neighbour_points)
        current_inner_correct = ((distance_inner <= distance_outer) if inner_is_nearer
                                 else (distance_inner >= distance_outer))
        if not current_inner_correct:
            geometry["inner_boundary"], geometry["outer_boundary"] = outer, inner
        row["boundary_order_source"] = "physical_semantic_neighbour_v1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    bundle = copy.deepcopy(source)
    changed = 0
    for sample in bundle["samples"]:
        changed += relabel_transposed_five_family(sample["line_instances"])
        reorder_boundaries(sample["line_instances"])
    bundle["schema_version"] = "badminton-court-annotations-bundle-1.2-physical-bwf"
    bundle["dataset"]["semantic_convention"] = "physical BWF court slots"
    bundle["dataset"]["derived_from"] = args.input.name
    bundle["dataset"]["split_policy"] = source["dataset"]["split_policy"]
    bundle["summary"]["physical_slot_relabelled_groups"] = changed
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "groups": len(bundle["samples"]),
                      "relabelled_five_family_groups": changed,
                      "splits": bundle["summary"]["split_counts"]}, indent=2))


if __name__ == "__main__":
    main()
