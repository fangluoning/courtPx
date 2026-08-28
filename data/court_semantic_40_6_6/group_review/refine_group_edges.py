#!/usr/bin/env python3
"""Generate smooth paint-stripe edge proposals inside human semantic corridors."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d, median_filter

ROOT = Path(__file__).resolve().parent
CLASS_BGR = {
    "baseline": (87, 64, 255),
    "short_service": (255, 213, 0),
    "doubles_long_service": (31, 210, 255),
    "singles_sideline": (111, 240, 101),
    "doubles_sideline": (255, 108, 181),
    "centre_line": (36, 138, 255),
}


def resample_polyline(points: np.ndarray, spacing=2.0):
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    total = cumulative[-1]
    if total < 20:
        raise ValueError("centreline is too short")
    distance = np.linspace(0, total, max(48, int(total / spacing) + 1))
    x = np.interp(distance, cumulative, points[:, 0])
    y = np.interp(distance, cumulative, points[:, 1])
    centre = np.column_stack([x, y])
    tangent = np.gradient(centre, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return distance / total, centre, normal


def sample_strip(field, centre, normal, offsets):
    x = centre[:, 0, None] + normal[:, 0, None] * offsets[None]
    y = centre[:, 1, None] + normal[:, 1, None] * offsets[None]
    return cv2.remap(field.astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def extend_rough_polyline(points, radius):
    """Extend both rough endpoints: clicks indicate location/direction, not stripe ends."""
    points = np.asarray(points, np.float32).copy()
    total = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    extension = float(np.clip(max(2.8 * radius, .08 * total), 36, 96))
    first = points[1] - points[0]
    last = points[-1] - points[-2]
    first /= np.linalg.norm(first) + 1e-9
    last /= np.linalg.norm(last) + 1e-9
    extended = np.vstack([points[0] - extension * first, points[1:-1], points[-1] + extension * last])
    return extended, extension, total


def longitudinal_paint_extent(brightness, path, original_start, original_end, spacing=2.0):
    """Find the two physical paint ends independently of the clicked endpoints."""
    profile = gaussian_filter1d(brightness[np.arange(len(path)), path], 1.15)
    n = len(profile)
    window = max(2, int(round(5.0 / spacing)))
    before = np.convolve(profile, np.ones(window) / window, mode="same")
    # Difference of means on the two sides of each possible transverse end edge.
    transition = np.zeros(n, np.float32)
    for i in range(window, n - window):
        transition[i] = float(np.mean(profile[i:i + window]) - np.mean(profile[i - window:i]))
    uncertainty = max(window * 2, int(round(34.0 / spacing)))
    start_hi = min(n - window - 1, original_start + uncertainty)
    end_lo = max(window, original_end - uncertainty)
    start_candidates = np.arange(window, start_hi + 1)
    end_candidates = np.arange(end_lo, n - window)
    start = int(start_candidates[np.argmax(transition[start_candidates])])
    end = int(end_candidates[np.argmin(transition[end_candidates])])
    if end - start < max(20, int(.45 * max(1, original_end - original_start))):
        # Conservative fallback for an unusually worn endpoint.
        start, end = original_start, original_end
    return start, end, profile, float(transition[start]), float(-transition[end])


def smooth_paint_ridge(response, offsets, t, original_start, original_end):
    """Estimate one globally smooth stripe centre from local bright candidates."""
    inner = np.flatnonzero(np.abs(offsets) <= .80 * np.max(np.abs(offsets)))
    candidates = offsets[inner[np.argmax(response[:, inner], axis=1)]]
    keep = np.zeros(len(t), dtype=bool)
    keep[original_start:original_end + 1] = True
    for _ in range(6):
        degree = min(3, int(keep.sum()) - 1)
        coefficients = np.polyfit(t[keep], candidates[keep], degree)
        residual = candidates - np.polyval(coefficients, t)
        median = np.median(residual[keep])
        mad = 1.4826 * np.median(np.abs(residual[keep] - median)) + .5
        new_keep = keep & (np.abs(residual - median) < max(3.0 * mad, 4.0))
        if new_keep.sum() < 20 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coefficients = np.polyfit(t[keep], candidates[keep], min(3, int(keep.sum()) - 1))
    predicted = np.polyval(coefficients, t)
    return np.argmin(np.abs(offsets[None, :] - predicted[:, None]), axis=1)


def robust_spline(t, values, valid, smoothing):
    keep = valid & np.isfinite(values)
    # Occluding crossings and asymmetric bright flooring can leave sparse but
    # still reliable cross-sections. Twelve distributed sections suffice for a
    # strongly regularised cubic curve; demanding a fixed image fraction would
    # discard an otherwise obvious stripe.
    if keep.sum() < 12:
        raise ValueError("insufficient coherent paint support")
    # A low-order perspective/lens trend rejects service ticks, crossings and
    # lettering before the flexible spline sees them. Starting with a flexible
    # spline would interpolate those protrusions and make the boundary wavy.
    for _ in range(4):
        degree = min(2, keep.sum() - 1)
        trend = np.polyval(np.polyfit(t[keep], values[keep], degree), t)
        residual = values - trend
        mad = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep]))) + .35
        new_keep = keep & (np.abs(residual) < max(3.2 * mad, 3.0))
        if new_keep.sum() < 12 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    for _ in range(4):
        spline = UnivariateSpline(t[keep], values[keep], k=min(3, keep.sum() - 1), s=keep.sum() * smoothing)
        residual = values - spline(t)
        mad = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep]))) + .35
        new_keep = keep & (np.abs(residual) < max(3.2 * mad, 2.5))
        if new_keep.sum() < 12 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    final_spline = UnivariateSpline(t[keep], values[keep], k=min(3, keep.sum() - 1), s=keep.sum() * smoothing)
    trend = np.polyfit(t[keep], values[keep], min(2, keep.sum() - 1))
    return final_spline, keep, trend


def stable_spline_eval(spline, support_t, trend, grid):
    """Use the spline on paint support and the global perspective trend outside it."""
    lo, hi = float(np.min(support_t)), float(np.max(support_t))
    clipped = np.clip(grid, lo, hi)
    values = spline(clipped)
    below = grid < lo; above = grid > hi
    values[below] = np.polyval(trend, grid[below])
    values[above] = np.polyval(trend, grid[above])
    return values


def snap_smooth_edge_to_gradient(value_image, edge, centre):
    """Sub-pixel final snap to the paint/floor gradient, limited to ±2 px."""
    inward = centre - edge
    inward /= np.linalg.norm(inward, axis=1, keepdims=True) + 1e-9
    offsets = np.linspace(-3.0, 4.0, 15, dtype=np.float32)
    x = edge[:, 0, None] + inward[:, 0, None] * offsets[None]
    y = edge[:, 1, None] + inward[:, 1, None] * offsets[None]
    profiles = cv2.remap(value_image.astype(np.float32), x.astype(np.float32), y.astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    profiles = gaussian_filter1d(profiles, .8, axis=1)
    gradient = np.diff(profiles, axis=1)
    best = np.argmax(gradient, axis=1)
    shift = .5 * (offsets[best] + offsets[best + 1]) - .45
    shift = np.clip(gaussian_filter1d(shift.astype(np.float32), 8.0), -2.0, 2.0)
    return edge + shift[:, None] * inward


def refine_instance(image, centre_points, corridor_radius=None):
    h, w = image.shape[:2]
    # The clicked polyline is deliberately coarse. Keep enough room for the full
    # near-camera paint width plus annotation error; perspective is handled by
    # the fitted width curve, not by a restrictive global width ceiling.
    radius = corridor_radius or int(np.clip(.042 * max(h, w), 26, 42))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    clicked = np.asarray(centre_points, np.float32)
    extended, endpoint_extension, clicked_length = extend_rough_polyline(clicked, radius)
    t, rough, normal = resample_polyline(extended)
    extended_length = clicked_length + 2 * endpoint_extension
    original_start = int(np.argmin(np.abs(t - endpoint_extension / extended_length)))
    original_end = int(np.argmin(np.abs(t - (endpoint_extension + clicked_length) / extended_length)))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value = hsv[..., 2].astype(np.float32)
    local = cv2.GaussianBlur(value, (0, 0), 7)
    # Neutral bright/grey paint response. Search remains inside the human corridor,
    # so high-contrast venue lettering elsewhere in the image is unreachable.
    response_image = value + 2.50 * np.maximum(value - local, 0)
    response = sample_strip(response_image, rough, normal, offsets)
    brightness = sample_strip(value, rough, normal, offsets)
    path = smooth_paint_ridge(response, offsets, t, original_start, original_end)
    endpoint_path = path
    paint_start, paint_end, _, start_edge_contrast, end_edge_contrast = longitudinal_paint_extent(
        brightness, endpoint_path, original_start, original_end
    )
    # Retain the detected transverse end sections. The returned A/B curves then
    # close into a four-sided paint polygon at the real colour transitions.
    section = slice(paint_start, paint_end + 1)
    rough = rough[section]
    normal = normal[section]
    response = response[section]
    brightness = brightness[section]
    path = path[section]
    t = np.linspace(0.0, 1.0, len(rough))
    smooth_brightness = gaussian_filter1d(brightness, 1.0, axis=1)
    edge_a = np.full(len(t), np.nan, np.float32)
    edge_b = np.full(len(t), np.nan, np.float32)
    contrast = np.zeros(len(t), np.float32)
    for i, c in enumerate(path):
        profile = smooth_brightness[i]
        flank = max(5, int(.18 * len(offsets)))
        background_left = float(np.median(profile[:flank]))
        background_right = float(np.median(profile[-flank:]))
        seed_lo, seed_hi = max(0, c - 5), min(len(offsets), c + 6)
        seed = seed_lo + int(np.argmax(profile[seed_lo:seed_hi]))
        peak = float(profile[seed])
        contrast_left = peak - background_left
        contrast_right = peak - background_right
        contrast[i] = min(contrast_left, contrast_right)
        # Each side gets its own floor model. This is essential when one side of
        # a white stripe is dark court material and the other is brighter grey.
        threshold_left = background_left + max(2.0, .20 * contrast_left)
        threshold_right = background_right + max(2.0, .20 * contrast_right)
        left = seed
        while left > 0 and profile[left] >= threshold_left:
            left -= 1
        right = seed
        while right < len(offsets) - 1 and profile[right] >= threshold_right:
            right += 1
        left = min(seed, left + 1)
        right = max(seed, right - 1)
        width = offsets[right] - offsets[left]
        if not (1.5 <= width <= min(60, 1.60 * radius) and contrast[i] > 3.0):
            continue
        # Subpixel threshold crossings are the actual white/ground colour boundary.
        if left > 0:
            v0, v1 = profile[left - 1], profile[left]
            alpha = float(np.clip((threshold_left - v0) / (v1 - v0 + 1e-6), 0, 1))
            left_offset = offsets[left - 1] + alpha * (offsets[left] - offsets[left - 1])
        else:
            left_offset = offsets[left]
        if right < len(offsets) - 1:
            v0, v1 = profile[right], profile[right + 1]
            alpha = float(np.clip((threshold_right - v0) / (v1 - v0 + 1e-6), 0, 1))
            right_offset = offsets[right] + alpha * (offsets[right + 1] - offsets[right])
        else:
            right_offset = offsets[right]
        edge_a[i], edge_b[i] = left_offset, right_offset
    width = edge_b - edge_a
    provisional = np.isfinite(width)
    if provisional.sum() < 12:
        raise ValueError("paint stripe not found in the human corridor")
    # Width is allowed to change smoothly under perspective. Reject deviations
    # from that trend rather than comparing every section with one fixed width.
    valid = provisional.copy()
    for _ in range(4):
        trend = np.polyval(np.polyfit(t[valid], width[valid], min(2, valid.sum() - 1)), t)
        residual = width - trend
        mad = 1.4826 * np.median(np.abs(residual[valid] - np.median(residual[valid]))) + .35
        new_valid = valid & (np.abs(residual) < max(2.8 * mad, 2.2))
        if new_valid.sum() < 12 or np.array_equal(new_valid, valid):
            break
        valid = new_valid
    centre_observed = (edge_a + edge_b) / 2
    width_observed = edge_b - edge_a
    centre_fill = median_filter(np.where(valid, centre_observed, np.nanmedian(centre_observed[valid])), size=3)
    width_fill = median_filter(np.where(valid, width_observed, np.nanmedian(width_observed[valid])), size=3)
    spline_centre, keep_centre, centre_trend = robust_spline(t, centre_fill, valid, smoothing=18.0)
    spline_width, keep_width, width_trend = robust_spline(t, width_fill, valid, smoothing=24.0)
    grid = np.linspace(0.0, 1.0, max(180, len(t) * 2))
    rough_x = np.interp(grid, t, rough[:, 0]); rough_y = np.interp(grid, t, rough[:, 1])
    nx = np.interp(grid, t, normal[:, 0]); ny = np.interp(grid, t, normal[:, 1]); nn = np.hypot(nx, ny) + 1e-9; nx /= nn; ny /= nn
    base = np.column_stack([rough_x, rough_y]); normal_grid = np.column_stack([nx, ny])
    centre_offset = np.clip(stable_spline_eval(spline_centre, t[keep_centre], centre_trend, grid), -.65 * radius, .65 * radius)
    width_fit = np.clip(stable_spline_eval(spline_width, t[keep_width], width_trend, grid), 1.5, min(56, 1.65 * radius))
    oa = centre_offset - width_fit / 2; ob = centre_offset + width_fit / 2
    # One semantic instance is always one uninterrupted smooth ribbon. Court
    # crossings never split or taper either ribbon; their polygons deliberately
    # overlap and the shared pixels belong to both semantic line instances.
    refined_a = base + oa[:, None] * normal_grid
    refined_b = base + ob[:, None] * normal_grid
    refined_centre = base + centre_offset[:, None] * normal_grid
    refined_a = snap_smooth_edge_to_gradient(value, refined_a, refined_centre)
    refined_b = snap_smooth_edge_to_gradient(value, refined_b, refined_centre)
    median_width = float(np.median(width_observed[valid]))
    confidence = float(np.clip(.45 * valid.mean() + .35 * min(1., np.median(contrast[valid]) / 22.) + .20 * min(1., median_width / 5.), 0, 1))
    return {
        "method": "constant_width_at_crossing_overlap_ribbon_v8",
        "status": "ai_proposed_pending_review",
        "corridor_radius_px": radius,
        "endpoint_search_extension_px": endpoint_extension,
        "start_edge_contrast": start_edge_contrast,
        "end_edge_contrast": end_edge_contrast,
        "support_fraction": float(valid.mean()),
        "median_paint_width_px": median_width,
        "median_contrast": float(np.median(contrast[valid])),
        "confidence": confidence,
        "refined_centerline_oriented_px": refined_centre.round(3).tolist(),
        "edge_a_oriented_px": refined_a.round(3).tolist(),
        "edge_b_oriented_px": refined_b.round(3).tolist(),
    }


def _closest_curve_crossing(curve, boundary):
    curve = np.asarray(curve, np.float64)
    boundary = np.asarray(boundary, np.float64)
    distance2 = np.sum((curve[:, None, :] - boundary[None, :, :]) ** 2, axis=2)
    i, j = np.unravel_index(int(np.argmin(distance2)), distance2.shape)
    # Use bounded segment intersections near the closest samples. Infinite
    # tangent-line intersections create the small outward spikes seen at corners.
    intersections = []
    for ic in range(max(0, i - 5), min(len(curve) - 1, i + 6)):
        p, r = curve[ic], curve[ic + 1] - curve[ic]
        for ib in range(max(0, j - 5), min(len(boundary) - 1, j + 6)):
            q, s = boundary[ib], boundary[ib + 1] - boundary[ib]
            cross = r[0] * s[1] - r[1] * s[0]
            if abs(cross) <= 1e-9:
                continue
            qp = q - p
            alpha = (qp[0] * s[1] - qp[1] * s[0]) / cross
            beta = (qp[0] * r[1] - qp[1] * r[0]) / cross
            if -.001 <= alpha <= 1.001 and -.001 <= beta <= 1.001:
                intersections.append((ic + float(alpha), p + alpha * r))
    if intersections:
        parameter, point = min(intersections, key=lambda x: abs(x[0] - i))
        return parameter, 0.0, point
    return float(i), float(np.sqrt(distance2[i, j])), .5 * (curve[i] + boundary[j])


def _resample_for_topology(points, count=240):
    points = np.asarray(points, np.float64)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    distance = np.linspace(0, cumulative[-1], count)
    return np.column_stack([np.interp(distance, cumulative, points[:, 0]),
                            np.interp(distance, cumulative, points[:, 1])])


def _regularize_unresolved_parallel_lines(instances):
    """Use topology as a conservative fallback for merged tiny far lines."""
    usable = [x for x in instances if len(x.get("geometry", {}).get("centerline", [])) >= 2 and
              "edge_a_oriented_px" in x.get("ai_refinement", {})]
    sampled = [_resample_for_topology(x["geometry"]["centerline"]) for x in usable]
    directions = []
    for curve in sampled:
        direction = curve[-1] - curve[0]
        directions.append(direction / (np.linalg.norm(direction) + 1e-9))
    for i, line in enumerate(usable):
        proposal = line["ai_refinement"]
        a = np.asarray(proposal["edge_a_oriented_px"], np.float64)
        b = np.asarray(proposal["edge_b_oriented_px"], np.float64)
        measured_width = float(np.median(np.linalg.norm(a - b, axis=1)))
        best_separation = np.inf
        for j, other in enumerate(usable):
            if i == j or abs(float(np.dot(directions[i], directions[j]))) < .965:
                continue
            separation = float(np.sqrt(np.min(np.sum((sampled[i][:, None] - sampled[j][None, :]) ** 2, axis=2))))
            if 2.0 < separation < best_separation:
                best_separation = separation
        if not np.isfinite(best_separation) or measured_width <= .52 * best_separation:
            continue
        centre = _resample_for_topology(line["geometry"]["centerline"], len(a))
        tangent = np.gradient(centre, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        fallback_width = float(np.clip(.34 * best_separation, 1.5, measured_width))
        proposal["refined_centerline_oriented_px"] = centre.round(3).tolist()
        proposal["edge_a_oriented_px"] = (centre - .5 * fallback_width * normal).round(3).tolist()
        proposal["edge_b_oriented_px"] = (centre + .5 * fallback_width * normal).round(3).tolist()
        proposal["far_line_topology_fallback"] = True
        proposal["parallel_spacing_px"] = best_separation
        proposal["fallback_width_px"] = fallback_width


def _curve_midpoint(points):
    """Return the arc-length midpoint of a polyline."""
    points = np.asarray(points, np.float64)
    if len(points) == 0:
        raise ValueError("empty curve")
    if len(points) == 1:
        return points[0]
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 1e-9:
        return points[len(points) // 2]
    target = .5 * cumulative[-1]
    return np.array([np.interp(target, cumulative, points[:, 0]),
                     np.interp(target, cumulative, points[:, 1])])


def canonicalize_boundary_roles(record):
    """Order A/B so A faces the court interior and B faces away from it.

    The reference is estimated from all reviewed semantic centreline midpoints,
    not from image coordinates or curve drawing direction.  This makes the
    convention stable under rotation, perspective, and reversed endpoints.
    """
    instances = record.get("semantic_instances", [])
    midpoints = []
    for instance in instances:
        centre = instance.get("geometry", {}).get("centerline", [])
        if len(centre) >= 2:
            midpoints.append(_curve_midpoint(centre))
    if len(midpoints) < 2:
        return record
    reference = np.median(np.asarray(midpoints), axis=0)

    def order(container, key_a, key_b):
        if not container or len(container.get(key_a, [])) < 2 or len(container.get(key_b, [])) < 2:
            return None
        midpoint_a = _curve_midpoint(container[key_a])
        midpoint_b = _curve_midpoint(container[key_b])
        distance_a = float(np.linalg.norm(midpoint_a - reference))
        distance_b = float(np.linalg.norm(midpoint_b - reference))
        swapped = distance_a > distance_b
        if swapped:
            container[key_a], container[key_b] = container[key_b], container[key_a]
            distance_a, distance_b = distance_b, distance_a
        return {"swapped": swapped, "inner_distance_px": distance_a, "outer_distance_px": distance_b}

    for instance in instances:
        previous_roles = instance.get("boundary_roles", {})
        manual_override = bool(previous_roles.get("manual_override"))
        geometry_result = None if manual_override else order(instance.get("geometry", {}), "edge_a", "edge_b")
        proposal_result = None if manual_override else order(instance.get("ai_refinement", {}), "edge_a_oriented_px", "edge_b_oriented_px")
        if geometry_result or proposal_result:
            instance["boundary_roles"] = {
                "edge_a": "court_or_rule_region_interior",
                "edge_b": "court_or_rule_region_exterior",
                "interior_reference_oriented_px": reference.round(3).tolist(),
                "ordering_method": "distance_to_multiline_interior_reference_v1",
                "geometry": geometry_result,
                "ai_refinement": proposal_result,
            }
        elif manual_override:
            instance["boundary_roles"] = {
                "edge_a": "court_or_rule_region_interior",
                "edge_b": "court_or_rule_region_exterior",
                "manual_override": True,
                "ordering_method": "human_swap_v1",
            }
    record.setdefault("annotation_spec", {})["boundary_convention"] = {
        "edge_a": "inner_boundary",
        "edge_b": "outer_boundary",
        "ordering_method": "distance_to_multiline_interior_reference_v1",
    }
    return record


def enforce_semantic_crossing_extents(record, image=None):
    """Clip every terminal crossing to its outer edge; never rely on class names."""
    instances = record.get("semantic_instances", [])
    _regularize_unresolved_parallel_lines(instances)
    usable = [x for x in instances if len(x.get("geometry", {}).get("centerline", [])) >= 2 and
              "edge_a_oriented_px" in x.get("ai_refinement", {})]
    sampled = {id(x): _resample_for_topology(x["geometry"]["centerline"]) for x in usable}
    for line in usable:
        proposal = line.get("ai_refinement", {})
        human = sampled[id(line)]
        direction = human[-1] - human[0]
        direction /= np.linalg.norm(direction) + 1e-9
        for endpoint, point in (("start", human[0]), ("end", human[-1])):
            candidates_other = []
            for other in usable:
                if other is line:
                    continue
                other_human = sampled[id(other)]
                other_direction = other_human[-1] - other_human[0]
                other_direction /= np.linalg.norm(other_direction) + 1e-9
                if abs(float(np.dot(direction, other_direction))) > .80:
                    continue
                distance = float(np.min(np.linalg.norm(other_human - point, axis=1)))
                if distance <= 24.0:
                    candidates_other.append((distance, other))
            if not candidates_other:
                continue
            crossing = min(candidates_other, key=lambda x: x[0])[1]
            cp = crossing["ai_refinement"]
            boundaries = [cp["edge_a_oriented_px"], cp["edge_b_oriented_px"]]
            clipped = 0
            for key in ("edge_a_oriented_px", "edge_b_oriented_px"):
                curve = np.asarray(proposal[key], np.float64)
                candidates = [_closest_curve_crossing(curve, boundary) for boundary in boundaries]
                candidates = [x for x in candidates if x[1] <= 9.0]
                if not candidates:
                    continue
                # The outer baseline edge is the crossing farther in the endpoint
                # direction; the region between the two crossings remains shared.
                chosen = min(candidates, key=lambda x: x[0]) if endpoint == "start" else max(candidates, key=lambda x: x[0])
                parameter, _, point = chosen
                if (endpoint == "start" and parameter > .22 * len(curve)) or (endpoint == "end" and parameter < .78 * len(curve)):
                    continue
                if endpoint == "start":
                    index = min(len(curve) - 1, int(np.ceil(parameter)))
                    curve = np.vstack([point, curve[index:]])
                else:
                    index = max(0, int(np.floor(parameter)))
                    curve = np.vstack([curve[:index + 1], point])
                proposal[key] = curve.round(3).tolist()
                clipped += 1
            if clipped:
                proposal["terminal_crossing_outer_edge_clipped"] = True
                proposal["overlap_policy"] = "continuous_both_lines_shared_pixels"
    return canonicalize_boundary_roles(record)


def draw_result(image, record):
    out = image.copy()
    for instance in record.get("semantic_instances", []):
        colour = CLASS_BGR.get(instance.get("class_id"), (255, 255, 255))
        rough = np.asarray(instance.get("geometry", {}).get("centerline", []), np.float32)
        if len(rough) >= 2:
            cv2.polylines(out, [np.rint(rough).astype(np.int32)], False, colour, 2, cv2.LINE_AA)
        proposal = instance.get("ai_refinement")
        if not proposal or "edge_a_oriented_px" not in proposal or "edge_b_oriented_px" not in proposal:
            continue
        a = np.asarray(proposal["edge_a_oriented_px"], np.float32)
        b = np.asarray(proposal["edge_b_oriented_px"], np.float32)
        polygon = np.vstack([a, b[::-1]])
        layer = out.copy()
        cv2.fillPoly(layer, [np.rint(polygon).astype(np.int32)], colour, cv2.LINE_AA)
        out = cv2.addWeighted(out, .70, layer, .30, 0)
        cv2.polylines(out, [np.rint(a).astype(np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(out, [np.rint(b).astype(np.int32)], False, (10, 10, 10), 1, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    rows = list(csv.DictReader((ROOT / "group_annotation_index.csv").open(encoding="utf-8-sig")))[:args.count]
    output = ROOT / "ai_edge_review"
    output.mkdir(exist_ok=True)
    summary = []
    for row in rows:
        group = row["group_id"]
        path = ROOT / "annotations" / f"{group}.json"
        record = json.loads(path.read_text())
        image = cv2.imread(str(ROOT / "oriented" / f"{group}.jpg"))
        success = 0
        for instance in record.get("semantic_instances", []):
            centre = instance.get("geometry", {}).get("centerline", [])
            if len(centre) < 2:
                continue
            try:
                instance["ai_refinement"] = refine_instance(image, centre)
                success += 1
            except Exception as exc:
                instance["ai_refinement"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        enforce_semantic_crossing_extents(record, image)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        overlay = draw_result(image, record)
        overlay_path = output / f"{group}.jpg"
        cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 96])
        confidences = [x.get("ai_refinement", {}).get("confidence") for x in record.get("semantic_instances", [])]
        confidences = [x for x in confidences if x is not None]
        summary.append({"group_id": group, "instances": len(record.get("semantic_instances", [])), "refined": success,
                        "mean_confidence": float(np.mean(confidences)) if confidences else 0., "overlay": str(overlay_path.resolve())})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
