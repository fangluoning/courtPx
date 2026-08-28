# CourtPX

Official research repository for **CourtPX**, a semantic-keypoint-driven
framework for structured badminton-court recognition. CourtPX predicts nine
classes of semantic court junctions with a compact multi-resolution network,
reconstructs semantic court lines using topology-aware geometric reasoning,
and generates singles/doubles IN/OUT regions.

## Repository contents

```text
court_recognition/
├── notebooks/
│   ├── CourtPX_HRNet_Semantic_Keypoints_40_6_6.ipynb
│   ├── DeepLSD_Adapted_40_6_6.ipynb
│   ├── MonoTrack_Adapted_40_6_6.ipynb
│   └── Kopania_Adapted_40_6_6.ipynb
├── baselines/hrnet_keypoint/weights/   # Three CourtPX checkpoints
└── evaluation/                         # Unified region evaluation

data/court_semantic_40_6_6/
├── dataset_v1/
│   ├── annotations_only/               # Frozen 40/6/6 annotation bundle
│   ├── release/annotations/            # Per-capture semantic annotations
│   ├── release/schema/                 # Machine-readable schema
│   ├── release/splits/                 # Group-disjoint split files
│   └── tools/                          # Export and validation utilities
└── group_review/                       # Browser-based annotation tool
```

The four notebooks are self-contained implementations of CourtPX and the
three comparison pipelines used in the experiments. `MonoTrack-Adapted`
implements MonoTrack's colour-based line extraction, Hough-line grouping, and
standard badminton-court fitting in the common evaluation protocol. It is an
adapted reimplementation rather than a bit-exact copy of third-party code.

## Dataset annotations

This repository releases the semantic annotations added for 52 real-world
badminton capture groups, together with the taxonomy, JSON schema, manifests,
and frozen capture-group-disjoint 40/6/6 split. The annotations contain semantic
court-line identities, topology, centre lines, and reviewed inner/outer paint
boundaries.

See the [dataset usage guide](data/court_semantic_40_6_6/dataset_v1/README.md)
for the JSON fields, coordinate conversion, semantic categories, split
protocol, and a minimal Python loader. The detailed annotation rules remain in
the existing [annotation protocol](data/court_semantic_40_6_6/group_review/ANNOTATION_PROTOCOL.md).

Only annotation files are distributed here. Source images and video frames are
not included because they originate from the underlying third-party dataset and
remain subject to its redistribution terms. To rerun the notebooks, place the
corresponding released images in:

```text
data/court_semantic_40_6_6/dataset_v1/release/images/
```

## Annotation tool

The browser-based semantic court annotation tool is located in
`data/court_semantic_40_6_6/group_review/`. After preparing the local workspace
assets described in its annotation protocol, run:

```bash
cd data/court_semantic_40_6_6/group_review
python annotation_server.py
```

The server automatically selects an available local port and prints the exact
URL to open. A port may still be supplied explicitly with `--port <PORT>` when
required. The tool supports semantic line annotation and automatic estimation
of the two paint-edge contours; all automatically proposed contours remain
subject to human review.

## Evaluation

Unified pixel-level evaluation can be reproduced with:

```bash
python court_recognition/evaluation/unified_region_metrics.py
```

The released summary tables are stored under
`court_recognition/evaluation/results/`.

## Environment

The notebooks were developed with Python 3, Jupyter, PyTorch, torchvision,
OpenCV, NumPy, pandas, SciPy, scikit-image, and Matplotlib. DeepLSD-specific
dependencies and the official pretrained checkpoint are obtained by its
notebook when required.

## Citation

Citation information will be added after publication.

## License

Copyright © 2026 CourtPX Authors. **All rights reserved.** This is proprietary
research material, not open-source software or open data. Public visibility of
the repository grants no permission to use, copy, modify, redistribute, train
on, evaluate on, or create derivative works from its code, annotations, model
weights, or documentation. See [LICENSE](LICENSE) for the full terms.
