"""
homography.py — map each camera's pixel coordinates onto its store's shared
floor-plan (layout) coordinate system.

KEY DESIGN (why this file exists):
  Re-ID by appearance (HSV colour histogram) is fragile — "everyone in black"
  defeats it. Instead we put every camera's detections onto ONE shared floor
  plan per store, so identity / dedup / zones / heatmaps all become GEOMETRY.

COORDINATE SYSTEMS — IMPORTANT:
  Reference data is per-CAMERA and per-STORE. Nothing is shared between stores.
    • Each STORE has its own layout image (destination space):
        Store 1 → "Store 1 - layout.png"  (1538×788, landscape)
        Store 2 → "store 2 - layout.png"   (960×1210, portrait)
    • Each CAMERA has its own tie-points and its own 3×3 matrix H
      mapping that camera's pixels → its store's layout pixels.
  => 8 cameras = 8 matrices, grouped into 2 layout coordinate systems.

Each camera's calibration lives in  tracker/homography_<camera_key>.json
camera_key examples: S1_CAM1, S1_CAM2, S1_CAM3, S1_CAM5,
                     S2_entry1, S2_entry2, S2_zone, S2_billing
"""

import os
import json
import numpy as np
import cv2

_BASE = os.path.dirname(os.path.abspath(__file__))


def _path(camera_key: str) -> str:
    return os.path.join(_BASE, f"homography_{camera_key}.json")


# ── Build ────────────────────────────────────────────────────────────────
def compute_homography(cam_pts, layout_pts):
    """cam_pts / layout_pts: lists of [x, y] (>=4, matched 1:1, not collinear).
    Returns (H 3x3 float64, inlier_count). Uses RANSAC to reject bad clicks."""
    src = np.asarray(cam_pts,    dtype=np.float64)
    dst = np.asarray(layout_pts, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need >=4 matched point pairs")
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("findHomography failed — points likely collinear")
    return H, int(mask.sum()) if mask is not None else len(src)


def save_homography(camera_key, store, layout_image, layout_size, cam_size,
                    cam_pts, layout_pts, mm_per_px=None):
    """Persist one camera's calibration to homography_<camera_key>.json."""
    H, inliers = compute_homography(cam_pts, layout_pts)
    data = {
        "_comment":     f"Homography {camera_key}: camera px -> {store} layout px",
        "camera_key":   camera_key,
        "store":        store,
        "layout_image": layout_image,        # destination image name (per store)
        "layout_size":  list(layout_size),   # [w, h] of the layout image
        "cam_size":     list(cam_size),       # [w, h] the tie-points were picked in
        "mm_per_px":    mm_per_px,            # real-world scale (per store), optional
        "src_points":   [list(map(float, p)) for p in cam_pts],
        "dst_points":   [list(map(float, p)) for p in layout_pts],
        "inliers":      inliers,
        "H":            H.tolist(),
    }
    with open(_path(camera_key), "w") as f:
        json.dump(data, f, indent=2)
    print(f"[HOMO] saved {camera_key}: {inliers}/{len(cam_pts)} inliers -> {_path(camera_key)}")
    return data


# ── Use ──────────────────────────────────────────────────────────────────
class Homography:
    """Loaded calibration for ONE camera. Projects feet → its store's layout."""

    def __init__(self, camera_key: str):
        with open(_path(camera_key)) as f:
            d = json.load(f)
        self.camera_key  = d["camera_key"]
        self.store       = d["store"]
        self.layout_image = d["layout_image"]
        self.layout_size = tuple(d["layout_size"])
        self.cam_size    = tuple(d.get("cam_size", (0, 0)))
        self.mm_per_px   = d.get("mm_per_px")
        self.H           = np.asarray(d["H"], dtype=np.float64)

    def project(self, x, y):
        """Camera pixel (x, y) → layout pixel (px, py).
        (x, y) must be in the SAME resolution the tie-points were picked in;
        pass feet in cam_size space — scale first if your detector runs smaller.)"""
        pt = np.array([[[float(x), float(y)]]], dtype=np.float64)
        px, py = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(px), float(py)

    def project_many(self, pts):
        if not pts:
            return []
        arr = np.array([[[float(x), float(y)] for x, y in pts]], dtype=np.float64)
        out = cv2.perspectiveTransform(arr, self.H)[0]
        return [(float(p[0]), float(p[1])) for p in out]

    def to_metres(self, px_dist):
        """Convert a layout-pixel distance to metres using the per-store scale."""
        return None if not self.mm_per_px else px_dist * self.mm_per_px / 1000.0


def load(camera_key: str) -> Homography:
    return Homography(camera_key)
