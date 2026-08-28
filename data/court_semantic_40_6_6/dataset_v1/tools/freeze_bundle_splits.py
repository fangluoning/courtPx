#!/usr/bin/env python3
"""Make the stratified annotations-only 41/6/5 split the sole release split."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
BUNDLE = ROOT / "annotations_only" / "badminton_court_annotations_v1.1.json"


def main() -> None:
    bundle = json.loads(BUNDLE.read_text(encoding="utf-8"))
    assignment = {sample["sample_id"]: sample["split"] for sample in bundle["samples"]}
    rows = [json.loads(line) for line in (RELEASE / "manifest.jsonl").read_text(
        encoding="utf-8").splitlines() if line]
    if set(assignment) != {row["sample_id"] for row in rows}:
        raise SystemExit("bundle and release sample IDs differ; refusing to rewrite splits")
    for row in rows:
        row["split"] = assignment[row["sample_id"]]
    (RELEASE / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    for split in ("train", "val", "test", "unassigned"):
        ids = [row["sample_id"] for row in rows if row["split"] == split]
        (RELEASE / "splits" / f"{split}.txt").write_text(
            "".join(sample_id + "\n" for sample_id in ids), encoding="utf-8")
    metadata = json.loads((RELEASE / "dataset.json").read_text(encoding="utf-8"))
    metadata["split_policy"] = {
        "unit": "capture_group",
        "status": "frozen",
        "method": bundle["dataset"]["split_policy"]["method"],
        "seed": bundle["dataset"]["split_policy"]["seed"],
        "ratios": bundle["dataset"]["split_policy"]["target_ratios"],
        "authoritative_source": "annotations_only/badminton_court_annotations_v1.1.json",
    }
    metadata["split_counts"] = {
        split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")
    }
    (RELEASE / "dataset.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metadata["split_counts"])


if __name__ == "__main__":
    main()
