from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "court_recognition" / "evaluation" / "unified_region_results"
OUT.mkdir(parents=True, exist_ok=True)


def execute_cells(path: Path, indices: list[int]) -> dict:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    ns = {
        "__name__": "__main__",
        "display": lambda *args, **kwargs: None,
    }
    for index in indices:
        source = "".join(notebook["cells"][index].get("source", []))
        exec(compile(source, f"{path.name}:cell-{index}", "exec"), ns)
    return ns


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def boundary_parts(pred: np.ndarray, gt: np.ndarray, tolerance: int) -> tuple[float, float, float]:
    kernel = np.ones((3, 3), np.uint8)
    pred_boundary = cv2.morphologyEx(pred.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    gt_boundary = cv2.morphologyEx(gt.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    if not pred_boundary.any() or not gt_boundary.any():
        return 0.0, 0.0, 0.0
    distance_to_gt = distance_transform_edt(~gt_boundary)
    distance_to_pred = distance_transform_edt(~pred_boundary)
    precision = float(np.mean(distance_to_gt[pred_boundary] <= tolerance))
    recall = float(np.mean(distance_to_pred[gt_boundary] <= tolerance))
    f1 = safe_div(2 * precision * recall, precision + recall)
    return precision, recall, f1


def region_row(method: str, sample_id: str, region: str, pred: np.ndarray | None, gt: np.ndarray | None) -> dict:
    if pred is None or gt is None:
        pred = np.zeros_like(gt, dtype=bool) if gt is not None else np.zeros((1, 1), dtype=bool)
        gt = np.asarray(gt, dtype=bool) if gt is not None else np.ones((1, 1), dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape:
        pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    tp = int(np.logical_and(pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    total = tp + tn + fp + fn
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    npv = safe_div(tn, tn + fn)
    dice = safe_div(2 * tp, 2 * tp + fp + fn)
    in_iou = safe_div(tp, tp + fp + fn)
    out_iou = safe_div(tn, tn + fp + fn)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    row = {
        "method": method,
        "sample_id": sample_id,
        "region": region,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "pixel_accuracy": safe_div(tp + tn, total),
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_specificity": specificity,
        "pixel_npv": npv,
        "pixel_f1_dice": dice,
        "in_iou": in_iou,
        "out_iou": out_iou,
        "mean_iou": 0.5 * (in_iou + out_iou),
        "balanced_accuracy": 0.5 * (recall + specificity),
        "mcc": safe_div(tp * tn - fp * fn, den),
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp),
        "success_iou50": float(in_iou >= 0.5),
    }
    for tolerance in (1, 2, 5):
        precision_b, recall_b, f1_b = boundary_parts(pred, gt, tolerance)
        row[f"boundary_precision_{tolerance}px"] = precision_b
        row[f"boundary_recall_{tolerance}px"] = recall_b
        row[f"boundary_f1_{tolerance}px"] = f1_b
    return row


def collect_hrnet() -> list[dict]:
    path = ROOT / "court_recognition/notebooks/HRNet_Keypoint_Matching_40_6_6.ipynb"
    ns = execute_cells(path, [1, 3, 5, 7, 9, 11, 12, 14, 16])
    rows = []
    test_ids = set(ns["split_ids"]["test"])
    for (seed, sample_id), artifact in ns["artifacts"].items():
        if sample_id not in test_ids:
            continue
        for region in ("doubles", "singles"):
            rows.append(region_row("HRNet-SJK", sample_id, f"{region}_seed{seed}",
                                   artifact[f"{region}_pred"], artifact[f"{region}_gt"]))
    return rows


def collect_deeplsd() -> list[dict]:
    path = ROOT / "court_recognition/notebooks/DeepLSD_All_Segments_Color_Length_40_6_6.ipynb"
    ns = execute_cells(path, [1, 3, 5, 7, 9, 11])
    rows = []
    for sample_id in ns["SPLITS"]["test"]:
        artifact = ns["artifacts"][sample_id]
        rows.append(region_row("DeepLSD-Adapted", sample_id, "frame",
                               artifact["frame_mask"], artifact["gt_frame_mask"]))
    return rows


def collect_farin() -> list[dict]:
    path = ROOT / "court_recognition/notebooks/Farin2004_Geometric_Keypoint_Matching_40_6_6.ipynb"
    ns = execute_cells(path, [1, 3, 5, 7, 9, 11, 13, 15])
    rows = []
    for sample_id in ns["SPLITS"]["test"]:
        artifact = ns["compact"][sample_id]
        rgb = ns["load_rgb"](sample_id)
        shape = rgb.shape[:2]
        H = np.asarray(artifact["H"], float) if artifact["H"] is not None else None
        gt_lines = ns["gt_lines"](sample_id)
        for region in ("doubles", "singles"):
            pred = ns["pred_region"](H, region, shape) if H is not None else None
            gt = ns["gt_region"](gt_lines, region, shape)
            rows.append(region_row("Farin-2004", sample_id, region, pred, gt))
    return rows


def collect_kopania() -> list[dict]:
    path = ROOT / "court_recognition/notebooks/Kopania2022_DeepSegmentation_40_6_6.ipynb"
    ns = execute_cells(path, [1, 5, 7, 9, 11, 13, 15])
    rows = []
    for artifact in ns["raw_test"]:
        pred = ns["dilate"](
            ns["best_mask"](artifact, ns["SCORE"], ns["MASK_THRESHOLD"]), ns["RADIUS"]
        )
        rows.append(region_row("Kopania-2022", artifact["sample_id"], "visible_court",
                               pred, artifact["gt"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["hrnet", "deeplsd", "farin", "kopania", "combine"])
    args = parser.parse_args()
    collectors = {
        "hrnet": collect_hrnet,
        "deeplsd": collect_deeplsd,
        "farin": collect_farin,
        "kopania": collect_kopania,
    }
    if args.method != "combine":
        frame = pd.DataFrame(collectors[args.method]())
        frame.to_csv(OUT / f"{args.method}_per_mask.csv", index=False)
        print(frame.groupby("method").mean(numeric_only=True).T.round(6))
        return

    frames = [pd.read_csv(OUT / f"{name}_per_mask.csv") for name in collectors]
    all_rows = pd.concat(frames, ignore_index=True)
    metric_columns = [column for column in all_rows.columns if column not in {
        "method", "sample_id", "region", "tp", "tn", "fp", "fn"
    }]
    summary = all_rows.groupby("method", sort=False)[metric_columns].mean().reset_index()
    all_rows.to_csv(OUT / "four_methods_per_mask.csv", index=False)
    summary.to_csv(OUT / "four_methods_summary.csv", index=False)
    print(summary.set_index("method").T.round(6))


if __name__ == "__main__":
    main()
