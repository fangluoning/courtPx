#!/usr/bin/env python3
"""Local group-level badminton court annotation server."""
from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2

from refine_group_edges import canonicalize_boundary_roles, enforce_semantic_crossing_extents, refine_instance

ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "annotations"
INDEX = ROOT / "group_annotation_index.csv"
CAMERA_POSITIONS = {
    "front_short_service",
    "rear_doubles_long_service",
    "left_sideline",
    "right_sideline",
    "baseline",
    "centre_line",
}


def load_rows():
    with INDEX.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def annotation_path(group_id: str) -> Path:
    if not group_id.startswith("set_katowice_") or any(x in group_id for x in ("/", "\\", "..")):
        raise ValueError("invalid group id")
    path = ANNOTATIONS / f"{group_id}.json"
    if not path.exists():
        raise FileNotFoundError(group_id)
    return path


def atomic_json_write(path: Path, payload: dict):
    fd, temporary = tempfile.mkstemp(prefix=path.stem + "-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def update_index(group_id: str, status: str):
    rows = load_rows()
    if not rows:
        return
    for row in rows:
        if row["group_id"] == group_id:
            row["review_status"] = status
    with INDEX.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def strip_legacy_junction_patches(payload: dict) -> dict:
    """Discard obsolete area patches that widened line crossings in v7."""
    for instance in payload.get("semantic_instances", []):
        instance.get("geometry", {}).pop("junction_patches", None)
        instance.get("normalized", {}).pop("junction_patches", None)
        instance.get("ai_refinement", {}).pop("junction_patches_oriented_px", None)
    return payload


class Handler(BaseHTTPRequestHandler):
    server_version = "CourtAnnotation/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def send_bytes(self, data: bytes, content_type: str, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload, status=200):
        self.send_bytes(json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        try:
            path = unquote(urlparse(self.path).path)
            if path == "/api/groups":
                rows = load_rows()
                for row in rows:
                    row["image_url"] = f"/assets/oriented/{row['group_id']}.jpg"
                    row["mask_url"] = f"/assets/masks/{row['group_id']}.png"
                return self.send_json(rows)
            if path.startswith("/api/group/"):
                gid = path.rsplit("/", 1)[-1]
                payload = json.loads(annotation_path(gid).read_text())
                return self.send_json(canonicalize_boundary_roles(strip_legacy_junction_patches(payload)))
            if path in ("/", "/index.html"):
                return self.send_bytes((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
            assets = {"/assets/oriented/": ROOT / "oriented", "/assets/masks/": ROOT / "masks"}
            for prefix, folder in assets.items():
                if path.startswith(prefix):
                    name = Path(path[len(prefix):]).name
                    file = folder / name
                    if not file.exists():
                        return self.send_json({"error": "not found"}, 404)
                    return self.send_bytes(file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")
            return self.send_json({"error": "not found"}, 404)
        except Exception as exc:
            return self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_POST(self):
        try:
            path = unquote(urlparse(self.path).path)
            if path.startswith("/api/refine/"):
                gid = path.rsplit("/", 1)[-1]
                target = annotation_path(gid)
                payload = strip_legacy_junction_patches(json.loads(target.read_text()))
                length = int(self.headers.get("Content-Length", "0"))
                request_payload = json.loads(self.rfile.read(length)) if length else {}
                camera_position = request_payload.get("camera_position")
                if camera_position not in CAMERA_POSITIONS:
                    return self.send_json({"error": "Select a valid required camera position first."}, 400)
                payload["camera_position"] = camera_position
                image = cv2.imread(str(ROOT / "oriented" / f"{gid}.jpg"))
                if image is None:
                    return self.send_json({"error": "oriented group image is missing"}, 400)
                success, failures = 0, []
                for instance in payload.get("semantic_instances", []):
                    centre = instance.get("geometry", {}).get("centerline", [])
                    if len(centre) < 2:
                        continue
                    try:
                        instance["ai_refinement"] = refine_instance(image, centre)
                        success += 1
                    except Exception as exc:
                        instance["ai_refinement"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
                        failures.append({"instance_id": instance.get("id"), "reason": str(exc)})
                enforce_semantic_crossing_extents(payload, image)
                atomic_json_write(target, payload)
                return self.send_json({"ok": True, "group_id": gid, "refined": success, "failures": failures, "record": payload})
            if not path.startswith("/api/group/"):
                return self.send_json({"error": "not found"}, 404)
            gid = path.rsplit("/", 1)[-1]
            target = annotation_path(gid)
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 8_000_000:
                return self.send_json({"error": "invalid body length"}, 400)
            payload = json.loads(self.rfile.read(length))
            if payload.get("group_id") != gid:
                return self.send_json({"error": "group id mismatch"}, 400)
            if payload.get("camera_position") not in CAMERA_POSITIONS:
                return self.send_json({"error": "Select a valid required camera position first."}, 400)
            strip_legacy_junction_patches(payload)
            canonicalize_boundary_roles(payload)
            payload.setdefault("review", {})["updated_at"] = datetime.now(timezone.utc).isoformat()
            payload["review"]["status"] = payload["review"].get("status", "pending")
            atomic_json_write(target, payload)
            update_index(gid, payload["review"]["status"])
            return self.send_json({"ok": True, "group_id": gid, "status": payload["review"]["status"]})
        except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
            return self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 400)
        except Exception as exc:
            return self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        default=0,
        type=int,
        help="TCP port (default: choose an available local port automatically)",
    )
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    actual_port = server.server_address[1]
    print(f"Annotation tool: http://{args.host}:{actual_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
