#!/usr/bin/env python3
"""Apply the requested train/test group exchange to the 40/6/6 split."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "annotations_only/badminton_court_annotations_v1.3_common_40_6_6.json"
OUTPUT = HERE.parent / "annotations_only/badminton_court_annotations_v1.4_swapped_40_6_6.json"
TEST_TO_TRAIN = "bct_4fa067eeba7d"
TRAIN_TO_TEST = "bct_ec30c5feba76"


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    bundle = copy.deepcopy(source)
    by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
    if by_id[TEST_TO_TRAIN]["split"] != "test":
        raise RuntimeError(f"{TEST_TO_TRAIN} is not in test")
    if by_id[TRAIN_TO_TEST]["split"] != "train":
        raise RuntimeError(f"{TRAIN_TO_TEST} is not in train")
    by_id[TEST_TO_TRAIN]["split"] = "train"
    by_id[TRAIN_TO_TEST]["split"] = "test"
    counts = Counter(sample["split"] for sample in bundle["samples"])
    if counts != {"train": 40, "val": 6, "test": 6}:
        raise RuntimeError(f"unexpected split counts: {counts}")
    bundle["schema_version"] = "badminton-court-annotations-bundle-1.4-swapped-40-6-6"
    bundle["dataset"]["derived_from"] = SOURCE.name
    bundle["dataset"]["split_policy"] = (
        "user-requested development split exchange: bct_4fa067eeba7d test-to-train "
        "and bct_ec30c5feba76 train-to-test; validation unchanged; camera metadata "
        "remains excluded from model input")
    bundle["summary"]["split_counts"] = dict(counts)
    bundle["summary"]["requested_exchange"] = {
        "test_to_train": TEST_TO_TRAIN,
        "train_to_test": TRAIN_TO_TEST,
    }
    bundle["summary"]["validation_ids"] = sorted(
        sample["sample_id"] for sample in bundle["samples"] if sample["split"] == "val")
    bundle["summary"]["test_ids"] = sorted(
        sample["sample_id"] for sample in bundle["samples"] if sample["split"] == "test")
    OUTPUT.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "split_counts": dict(counts),
        "validation_ids": bundle["summary"]["validation_ids"],
        "test_ids": bundle["summary"]["test_ids"],
    }, indent=2))


if __name__ == "__main__":
    main()
