#!/usr/bin/env python3
"""Create a deterministic group-disjoint 40/6/6 development split."""

from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import copy
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.1.json"
DEFAULT_OUTPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.3_common_40_6_6.json"


def topology_signature(sample: dict) -> str:
    counts = Counter(row["category_id"] for row in sample["line_instances"])
    return ";".join(f"{name}:{count}" for name, count in sorted(counts.items()))


def stable_rank(sample_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    bundle = copy.deepcopy(source)
    strata = defaultdict(list)
    for sample in bundle["samples"]:
        strata[topology_signature(sample)].append(sample)
    common = [signature for signature, rows in sorted(
        strata.items(), key=lambda item: (-len(item[1]), item[0]))[:2]]
    if [len(strata[key]) for key in common] != [25, 20]:
        raise RuntimeError("expected common topology counts 25 and 20")
    validation_ids, test_ids = set(), set()
    for signature in common:
        ordered = sorted(strata[signature], key=lambda row: stable_rank(row["sample_id"], args.seed))
        validation_ids.update(row["sample_id"] for row in ordered[:3])
        test_ids.update(row["sample_id"] for row in ordered[3:6])
    for sample in bundle["samples"]:
        sample["split"] = ("val" if sample["sample_id"] in validation_ids else
                           "test" if sample["sample_id"] in test_ids else "train")
    counts = Counter(row["split"] for row in bundle["samples"])
    assert counts == {"train": 40, "val": 6, "test": 6}
    bundle["schema_version"] = "badminton-court-annotations-bundle-1.3-common-40-6-6"
    bundle["dataset"]["derived_from"] = args.input.name
    bundle["dataset"]["split_policy"] = (
        "group-disjoint deterministic topology stratification; validation and test each "
        "contain three samples from each of the two common semantic topologies; all rare "
        "topologies remain in training; camera_position is not used")
    bundle["dataset"]["split_seed"] = args.seed
    bundle["summary"] = {
        **bundle.get("summary", {}),
        "split_counts": dict(counts),
        "common_topology_counts": {key: len(strata[key]) for key in common},
        "validation_ids": sorted(validation_ids),
        "test_ids": sorted(test_ids),
    }
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(bundle["summary"], indent=2))


if __name__ == "__main__":
    main()
