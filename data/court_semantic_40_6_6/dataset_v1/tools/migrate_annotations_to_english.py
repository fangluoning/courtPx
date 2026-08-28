#!/usr/bin/env python3
"""Replace display metadata in workspace annotations with BWF English terms."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[2] / "group_review" / "annotations"

LINE_NAMES = {
    "baseline": "Back Boundary Line",
    "short_service": "Short Service Line",
    "doubles_long_service": "Long Service Line for Doubles",
    "singles_sideline": "Side Line for Singles",
    "doubles_sideline": "Side Line for Doubles",
    "centre_line": "Centre Line",
}

NOTE_TRANSLATIONS = {
    "\u53d1\u7403\u524d\u7ebf": "Front Short Service Line camera position",
    "\u4e2d\u7ebf": "Centre Line camera position",
    "\u53d1\u7403\u7ebf": "Short Service Line camera position",
    "\u53cc\u6253\u53d1\u7403\u540e\u7ebf\u673a\u4f4d": "Rear Long Service Line for Doubles camera position",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    args = parser.parse_args()
    files = sorted(args.annotations.glob("*.json"))
    changed_instances = 0
    changed_notes = 0
    for path in files:
        record = json.loads(path.read_text(encoding="utf-8"))
        for instance in record.get("semantic_instances", []):
            class_id = instance.get("class_id")
            if class_id not in LINE_NAMES:
                raise ValueError(f"Unknown line class in {path.name}: {class_id}")
            if instance.get("class_name") != LINE_NAMES[class_id]:
                instance["class_name"] = LINE_NAMES[class_id]
                changed_instances += 1
        review = record.get("review", {})
        note = review.get("notes", "")
        if note in NOTE_TRANSLATIONS:
            review["notes"] = NOTE_TRANSLATIONS[note]
            changed_notes += 1
        rendered = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        if re.search(r"[\u3400-\u9fff]", rendered):
            raise ValueError(f"Untranslated CJK text remains in {path.name}")
        path.write_text(rendered, encoding="utf-8")
    print(f"files={len(files)} class_names_updated={changed_instances} notes_updated={changed_notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
