#!/usr/bin/env python3
"""Move two requested hard 7-line groups to train; replace with common 7-line groups."""

from collections import Counter
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "annotations_only/badminton_court_annotations_v1.5_train_specials_40_6_6.json"
OUTPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.6_train_hard_cases_40_6_6.json"
MOVES = {
    "bct_6e8344468422": ("test", "train"),
    "bct_d8eb81883684": ("val", "train"),
    "bct_b2ef7867043d": ("train", "test"),
    "bct_a8c2ac517c97": ("train", "val"),
}


def main():
    bundle = copy.deepcopy(json.loads(SOURCE.read_text()))
    by_id = {row["sample_id"]: row for row in bundle["samples"]}
    for sample_id, (old, new) in MOVES.items():
        if by_id[sample_id]["split"] != old:
            raise RuntimeError(f"{sample_id}: expected {old}, got {by_id[sample_id]['split']}")
        if len(by_id[sample_id]["line_instances"]) != 7:
            raise RuntimeError(f"replacement is not a 7-line group: {sample_id}")
        by_id[sample_id]["split"] = new
    counts = Counter(row["split"] for row in bundle["samples"])
    strata = {split: Counter(len(row["line_instances"]) for row in bundle["samples"]
                             if row["split"] == split) for split in ("train", "val", "test")}
    if counts != {"train": 40, "val": 6, "test": 6}:
        raise RuntimeError(counts)
    if strata["val"] != {5: 3, 7: 3} or strata["test"] != {5: 3, 7: 3}:
        raise RuntimeError(strata)
    bundle["schema_version"] = "badminton-court-annotations-bundle-1.6-train-hard-cases-40-6-6"
    bundle["dataset"]["derived_from"] = SOURCE.name
    bundle["dataset"]["split_policy"] = (
        "user-requested development split: bct_6e8344468422 and bct_d8eb81883684 "
        "moved to train; common 7-line train groups bct_b2ef7867043d and "
        "bct_a8c2ac517c97 replace them in test and validation respectively; "
        "strict group exclusivity and 5/7-line validation/test strata preserved"
    )
    bundle["summary"]["split_counts"] = dict(counts)
    bundle["summary"]["line_count_strata"] = {k: dict(v) for k, v in strata.items()}
    bundle["summary"]["requested_moves"] = {
        sample_id: {"from": old, "to": new} for sample_id, (old, new) in MOVES.items()}
    bundle["summary"]["validation_ids"] = sorted(
        row["sample_id"] for row in bundle["samples"] if row["split"] == "val")
    bundle["summary"]["test_ids"] = sorted(
        row["sample_id"] for row in bundle["samples"] if row["split"] == "test")
    OUTPUT.write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({"output": str(OUTPUT), "counts": dict(counts), "strata": {
        k: dict(v) for k, v in strata.items()}, "moves": bundle["summary"]["requested_moves"]}, indent=2))


if __name__ == "__main__":
    main()
