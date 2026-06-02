"""
render_zones.py — Overlay each camera's zone polygons onto its sample frame.

Zone coords are authored in a 640x480 space (FRAME_WIDTH x FRAME_HEIGHT),
the same size video_processor resizes every frame to before zone testing.
So we resize each CAM_X_frame.jpg to 640x480, draw the polygons + labels,
and save CAM_X_zones.jpg for visual verification.

Run:  python tracker/render_zones.py
Output: CAM_1_zones.jpg ... CAM_5_zones.jpg in the project root
"""

import os
import json
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # .../tracker
ROOT_DIR = os.path.dirname(BASE_DIR)                     # project root

FRAME_W, FRAME_H = 640, 480

PALETTE = [
    (0, 255, 0), (255, 165, 0), (0, 200, 255),
    (0, 0, 255), (255, 0, 255), (0, 255, 255), (128, 0, 255),
]


def render(cam_id: str):
    frame_path = os.path.join(ROOT_DIR, f"{cam_id}_frame.jpg")
    json_path  = os.path.join(BASE_DIR, f"zones_{cam_id}.json")
    out_path   = os.path.join(ROOT_DIR, f"{cam_id}_zones.jpg")

    if not os.path.exists(frame_path):
        print(f"[{cam_id}] SKIP — no frame at {frame_path}")
        return
    if not os.path.exists(json_path):
        print(f"[{cam_id}] SKIP — no zone json at {json_path}")
        return

    frame = cv2.imread(frame_path)
    if frame is None:
        print(f"[{cam_id}] SKIP — could not read frame")
        return
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))

    with open(json_path, "r") as f:
        data = json.load(f)
    zones = data.get("zones", {})

    # translucent fill on an overlay, then blend — so text stays readable
    overlay = frame.copy()
    for i, (name, pts) in enumerate(zones.items()):
        color = PALETTE[i % len(PALETTE)]
        poly  = np.array(pts, dtype=np.int32)
        cv2.fillPoly(overlay, [poly], color)
    frame = cv2.addWeighted(overlay, 0.30, frame, 0.70, 0)

    # solid outlines + labels on top
    for i, (name, pts) in enumerate(zones.items()):
        color = PALETTE[i % len(PALETTE)]
        poly  = np.array(pts, dtype=np.int32)
        cv2.polylines(frame, [poly], True, color, 2)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        # label with a dark backing box for legibility
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 3, cy - th - 4),
                      (cx + tw // 2 + 3, cy + 4), (0, 0, 0), -1)
        cv2.putText(frame, name, (cx - tw // 2, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # entry line, if any
    ex = data.get("entry_line_x", 0)
    ey = data.get("entry_line_y", 0)
    if ex and int(ex) > 0:
        cv2.line(frame, (int(ex), 0), (int(ex), FRAME_H), (255, 255, 255), 2)
        cv2.putText(frame, "ENTRY LINE", (int(ex) + 5, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    elif ey and int(ey) > 0:
        cv2.line(frame, (0, int(ey)), (FRAME_W, int(ey)), (255, 255, 255), 2)
        cv2.putText(frame, "ENTRY LINE", (10, int(ey) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, cam_id, (FRAME_W - 90, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    cv2.imwrite(out_path, frame)
    print(f"[{cam_id}] saved {out_path}  ({len(zones)} zones: {list(zones.keys())})")


if __name__ == "__main__":
    for n in range(1, 6):
        render(f"CAM_{n}")
    print("\nDone. Open CAM_1_zones.jpg ... CAM_5_zones.jpg in the project root.")
