#!/usr/bin/env python3
"""Keep both designated special groups in train and preserve a strict 40/6/6 split."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "annotations_only/badminton_court_annotations_v1.3_common_40_6_6.json"
OUTPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.5_train_specials_40_6_6.json"
TEST_TO_TRAIN = "bct_4fa067eeba7d"
REMAIN_TRAIN_ONLY = "bct_ec30c5feba76"
TRAIN_TO_TEST = "bct_5b5a1cb936e3"


def main() -> None:
    bundle = copy.deepcopy(json.loads(SOURCE.read_text(encoding="utf-8")))
    by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
    expected = {TEST_TO_TRAIN: "test", REMAIN_TRAIN_ONLY: "train", TRAIN_TO_TEST: "train"}
    for sample_id, split in expected.items():
        if by_id[sample_id]["split"] != split:
            raise RuntimeError(f"{sample_id}: expected {split}, got {by_id[sample_id]['split']}")
    by_id[TEST_TO_TRAIN]["split"] = "train"
    by_id[TRAIN_TO_TEST]["split"] = "test"
    counts = Counter(sample["split"] for sample in bundle["samples"])
    if counts != {"train": 40, "val": 6, "test": 6}:
        raise RuntimeError(f"unexpected split counts: {counts}")
    for sample_id in (TEST_TO_TRAIN, REMAIN_TRAIN_ONLY):
        if by_id[sample_id]["split"] != "train":
            raise RuntimeError(f"special group leaked outside train: {sample_id}")
    bundle["schema_version"] = "badminton-court-annotations-bundle-1.5-train-specials-40-6-6"
    bundle["dataset"]["derived_from"] = SOURCE.name
    bundle["dataset"]["split_policy"] = (
        "group-exclusive development split: both designated special groups remain train-only; "
        "bct_5b5a1cb936e3 is the next deterministic common 7-line group assigned to test; "
        "validation unchanged; camera metadata excluded from model input"
    )
    bundle["summary"]["split_counts"] = dict(counts)
    bundle["summary"]["train_only_special_ids"] = [TEST_TO_TRAIN, REMAIN_TRAIN_ONLY]
    bundle["summary"]["replacement_test_id"] = TRAIN_TO_TEST
    bundle["summary"]["validation_ids"] = sorted(
        row["sample_id"] for row in bundle["samples"] if row["split"] == "val")
    bundle["summary"]["test_ids"] = sorted(
        row["sample_id"] for row in bundle["samples"] if row["split"] == "test")
    OUTPUT.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT), "split_counts": dict(counts),
        "train_only_special_ids": bundle["summary"]["train_only_special_ids"],
        "validation_ids": bundle["summary"]["validation_ids"],
        "test_ids": bundle["summary"]["test_ids"],
    }, indent=2))


if __name__ == "__main__":
    main()
