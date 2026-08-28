# CourtPX semantic court annotations

This directory contains the semantic badminton-court annotations used by
CourtPX. It covers **52 fixed-camera capture groups** with a group-disjoint
split of **40 training, 6 validation, and 6 test groups**. Frames from the same
camera setup must never cross splits.

The detailed annotation procedure, edge-ordering rules, and review lifecycle
are documented in the existing
[`group_review/ANNOTATION_PROTOCOL.md`](../group_review/ANNOTATION_PROTOCOL.md).
This file explains how to consume the released JSON data.

## Files

```text
dataset_v1/
├── annotations_only/
│   └── badminton_court_annotations_v1.6_train_hard_cases_40_6_6.json
├── release/
│   ├── annotations/<sample_id>.json
│   ├── schema/annotation.schema.json
│   ├── splits/{train,val,test,unassigned}.txt
│   ├── dataset.json
│   ├── manifest.jsonl
│   └── taxonomy.json
└── tools/
```

Use `release/annotations/` as the public per-sample interface. The file under
`annotations_only/` is the frozen all-in-one bundle used by the experiment
notebooks. Source images are not redistributed here; after obtaining them from
their original source, place them at `release/images/<sample_id>.jpg` according
to `release/manifest.jsonl`.

## JSON structure

Each sample contains:

- `sample_id`: stable anonymized capture-group identifier;
- `image`: relative file name, width, height, and SHA-256 checksum;
- `capture_group`: group ID and camera-position category;
- `coordinate_system`: normalized-coordinate definition;
- `boundary_convention`: semantic meaning of inner and outer paint edges;
- `line_instances`: reviewed semantic court-line instances;
- `quality`: review status and geometry authority.

Each line instance contains `instance_id`, `category_id`,
`boundary_order_source`, and three polylines under `geometry`:

- `centerline`: semantic and topological reference line;
- `inner_boundary`: paint edge facing the court or rule-region interior;
- `outer_boundary`: paint edge facing away from that region.

The polylines may contain many points to preserve perspective effects and mild
image distortion. A pixel-level line mask can be rasterized from the area
between `inner_boundary` and `outer_boundary`. The centre line supports
topology reconstruction but is not itself an IN/OUT boundary.

## Coordinates and categories

Points are normalized `[x, y]` values with a top-left origin, `x` increasing to
the right, and `y` increasing downward. For an image of width `W` and height
`H`, convert them with `x_px = x * (W - 1)` and
`y_px = y * (H - 1)`.

Valid semantic categories are `baseline`, `short_service`,
`doubles_long_service`, `singles_sideline`, `doubles_sideline`, and
`centre_line`. Their authoritative names are defined in
`release/taxonomy.json`; structural constraints are defined in
`release/schema/annotation.schema.json`.

## Minimal loader

```python
import json
from pathlib import Path
import numpy as np

root = Path("data/court_semantic_40_6_6/dataset_v1/release")
sample_id = (root / "splits/test.txt").read_text().splitlines()[0]
record = json.loads((root / "annotations" / f"{sample_id}.json").read_text())

width, height = record["image"]["width"], record["image"]["height"]
scale = np.array([width - 1, height - 1], dtype=np.float32)

for line in record["line_instances"]:
    geometry = line["geometry"]
    centerline_px = np.asarray(geometry["centerline"], dtype=np.float32) * scale
    inner_px = np.asarray(geometry["inner_boundary"], dtype=np.float32) * scale
    outer_px = np.asarray(geometry["outer_boundary"], dtype=np.float32) * scale
    print(line["category_id"], centerline_px.shape, inner_px.shape, outer_px.shape)
```

## Split and validation protocol

Files in `release/splits/` contain one `sample_id` per line. Training and model
selection use only the training and validation groups; test groups must not be
used for fitting, threshold selection, or manual correction.

Validate the release with:

```bash
python data/court_semantic_40_6_6/dataset_v1/tools/validate_dataset.py \
  data/court_semantic_40_6_6/dataset_v1/release
```

Image checksum validation requires the corresponding files under
`release/images/`; the JSON annotations remain readable without them.

## License

These annotations are proprietary and covered by the repository-level
`LICENSE`. Public access does not grant permission to use, copy, modify,
redistribute, train on, evaluate on, or derive another dataset from them.
