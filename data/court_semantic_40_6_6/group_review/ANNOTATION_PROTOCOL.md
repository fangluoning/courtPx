# Group-level court annotation protocol

Each `set_katowice_*` directory is treated as one fixed-camera capture group. Geometry is estimated and reviewed once per group, then reused for every frame with the same camera geometry.

## Coordinate systems

1. `original_px`: pixel coordinates in the stored source frame.
2. `oriented_px`: coordinates after the recorded orientation operation. Current Katowice groups use `rotate_90_clockwise`.
3. `normalized`: oriented coordinates divided by `(oriented_width - 1, oriented_height - 1)`.
4. `court_m`: BWF metric coordinates in metres.

Every group JSON stores `T_original_to_oriented`. Confirmed topology additionally stores `H_court_to_oriented` and its inverse. These matrices provide deterministic conversion between a source frame, the reviewed upright image, and the standard court.

## Files

- `backgrounds/<group_id>.jpg`: temporal median of 25 uniformly sampled frames.
- `oriented/<group_id>.jpg`: upright group representative.
- `masks/<group_id>.png`: automatic paint-pixel proposal; not ground truth before review.
- `overlays/<group_id>.jpg`: pink paint proposal and yellow supporting segments.
- `annotations/<group_id>.json`: authoritative group record.
- `group_annotation_index.csv`: one row per group and review status.
- `line_review_sheet_*.jpg`: contact sheets for rapid first-pass inspection.

## Semantic rules

Every fixed-camera group must store one human-confirmed `camera_position` value. The required enum and display-name pairs are `front_short_service` (Front Short Service Line Position), `rear_doubles_long_service` (Rear Long Service Line for Doubles Position), `left_sideline` (Left Side Line Position), `right_sideline` (Right Side Line Position), `baseline` (Back Boundary Line Position), and `centre_line` (Centre Line Position). This is group metadata and is never inferred from pixel coordinates or copied from another group. A record cannot be saved or approved until the reviewer selects it.

Direction-independent annotation uses six paint classes: `baseline` (Back Boundary Line), `short_service` (Short Service Line), `doubles_long_service` (Long Service Line for Doubles), `singles_sideline` (Side Line for Singles), `doubles_sideline` (Side Line for Doubles), and `centre_line` (Centre Line). These display names follow the court diagram in the [BWF Laws of Badminton, Section 4.1](https://system.bwfbadminton.com/documents/folder_1_81/Statutes/CHAPTER-4---RULES-OF-THE-GAME/SECTION%204.1-%20Laws%20of%20Badminton.pdf). Left/right and near/far are inferred later from the jointly registered topology, rather than being manually encoded. The Centre Line supports topology registration but is not used as a singles/doubles IN/OUT outer boundary.

The same class may have several visible instances in one image. Every instance stores a centre polyline for semantic-topology training and optional `edge_a` / `edge_b` polylines for precise stripe-boundary refinement. Two endpoints are sufficient for an initially straight centreline. Curved or lens-distorted boundaries may use additional control points. Pixel and normalized coordinates are both stored.

Boundary order is semantic rather than dependent on drawing direction: `edge_a` is the paint edge facing the court interior (or the interior of the rule region defined by that line), while `edge_b` is the edge facing the exterior. After refinement, the two curves are ordered by their distance to an interior reference estimated jointly from all semantic centreline midpoints. The convention is therefore invariant to reversed clicks, image rotation, and perspective. For the centre line, which does not separate court from out-of-court, this ordering is deterministic but must not be interpreted as an IN/OUT boundary.

When the automatic interior reference is wrong for an individual line, the reviewer may select that line instance and swap only its A/B boundaries. The record then stores `boundary_roles.manual_override: true` and `ordering_method: human_swap_v1` on that instance. This human-confirmed order has precedence over automatic reordering during loading, saving, validation, and public export; every other line instance remains unchanged.

`ai_refinement` is a non-authoritative proposal generated only inside the human centreline corridor. Within that corridor, refinement behaves like a locally adaptive colour-selection (magic-wand) operation. It estimates the floor colour independently on the two sides of the stripe, selects the complete contiguous white/grey paint interval with a low edge threshold, and obtains its two sub-pixel threshold crossings. This asymmetric background model is required when dark court material lies on one side and brighter grey flooring lies on the other. The centre displacement and paint width are fitted jointly as strongly regularized, perspective-varying smooth curves. Abnormally wide sections caused by court-line crossings, repair marks, or short ticks are excluded before fitting.

Every semantic line is refined independently against the same image pixels. One instance is always represented by one uninterrupted centre curve and two uninterrupted smooth side curves. Pixel ownership is deliberately non-exclusive: at a court intersection, both ribbons continue through the crossing and the same white paint pixels belong to both semantic lines. A crossing never splits, shortens, or tapers either line.

The two clicked endpoints are not geometric endpoint labels. They only provide an approximate stripe location and longitudinal direction. Refinement extends the search beyond both clicks, follows a globally smooth paint ridge, and detects the actual white/grey-paint-to-floor transitions. Crossing evidence is excluded from width estimation but retained as shared overlap in every participating semantic ribbon.

At a terminal crossing, both ribbons retain the shared intersection area, but neither may protrude beyond the outer side of the crossing ribbon. This is enforced without relying on semantic class names: the two smooth boundaries are intersected as bounded polyline segments and clipped at the farther crossing in the endpoint direction.

No extra junction patch is added at a crossing. Such a patch makes the individual semantic ribbon wider and corrupts its boundary supervision. Each line instead retains the width predicted from its non-crossing support and continues through the crossing as one smooth ribbon. The geometric intersection of the two ribbons is naturally present in both instance masks, while their union covers the complete cross-shaped painted region.

After global smooth-curve fitting, each long edge receives a final gradient snap of at most two pixels. The displacement is heavily smoothed along the curve and placed slightly outside the gradient inflection to retain antialiased white/grey paint without absorbing a visible strip of floor.

When two close parallel far-court lines are too small for reliable colour separation, their annotated centre spacing supplies an image-specific scale. Any merged proposal wider than half that spacing falls back to a narrow ribbon centred on the coarse annotation (currently 34% of the measured separation). This fallback is relative to the observed topology and contains no fixed image position or fixed line angle.

The proposal stores a refined centreline, two smooth paint edges, support fraction, stripe width and confidence. Generating a proposal never overwrites human geometry. The review tool copies the proposed A/B curves into `geometry.edge_a` and `geometry.edge_b` only when the reviewer explicitly accepts them.

Review status is intentionally minimal: `pending`, `needs_revision`, or `approved`. Legacy intermediate statuses are migrated in the browser (`geometry_validated` becomes `approved`; the other intermediate statuses become `pending`). “Accept all AI contours” copies every valid A/B proposal into human geometry, marks the group `approved`, computes normalized coordinates, and saves the group atomically in one action.

## Review lifecycle

`pending` → `needs_revision` or `approved`.

Automatic proposals are non-authoritative until a human accepts them. Training code must only read records whose review status is `approved` (or the legacy-compatible `geometry_validated` value during migration).

## Propagation

For a frame with the recorded original dimensions, transform points with `T_original_to_oriented`. If a frame has different dimensions, normalize it to the group's recorded original size before applying the matrix. Geometry propagation is valid only while the camera remains fixed; a camera cut or physical camera movement starts a new group.

## Publication boundary

Files in `group_review/annotations/` are mutable annotation-workspace records, not the public dataset format. They intentionally retain automatic proposals, local source references, review state, and legacy compatibility fields. Experiments and releases must consume the versioned export defined in `../dataset_v1/`, whose normalized reviewed geometry is the only ground truth and whose split unit is the complete fixed-camera capture group.
