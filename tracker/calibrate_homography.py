"""
calibrate_homography.py — pick floor tie-points for ONE camera and compute its
homography to that store's layout. Run once per camera (8 times total).

Reference coordinates are DIFFERENT for every camera and every store, so this
tool is run per camera_key:  S1_CAM1, S1_CAM2, S1_CAM3, S1_CAM5,
                             S2_entry1, S2_entry2, S2_zone, S2_billing

TWO MODES
  1) Interactive (needs a display / full opencv-python, NOT headless):
       python calibrate_homography.py --camera S1_CAM1 --store S1 \
           --frame frame_S1_CAM1.jpg --layout "Store 1 - layout.png"
     Click a FLOOR point on the camera (left), then its match on the layout
     (right). Repeat >=4 times. Keys: s=save  u=undo  q=quit.
     Pick points ON THE FLOOR PLANE (tile junctions, shelf bases, door sill) —
     never a counter top (it's raised off the floor → breaks the planar model).

  2) Headless (no clicking) — supply matched pairs as JSON:
       python calibrate_homography.py --camera S1_CAM1 --store S1 \
           --frame frame_S1_CAM1.jpg --layout "Store 1 - layout.png" \
           --from-json pairs_S1_CAM1.json
     pairs file: {"cam_pts": [[x,y],...], "layout_pts": [[x,y],...]}

Either mode writes tracker/homography_<camera_key>.json and a *_verify.jpg
overlay (the camera's field-of-view projected onto the layout) so you can
eyeball that it landed in the right region.
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import homography as H


def render_verification(camera_key, frame, layout, hmat, cam_pts, layout_pts):
    """Project the camera frame's outline + a grid onto the layout and save it."""
    fh, fw = frame.shape[:2]
    vis = layout.copy()
    # project the frame border
    border = np.array([[[0, 0], [fw, 0], [fw, fh], [0, fh]]], dtype=np.float64)
    proj = cv2.perspectiveTransform(border, hmat)[0].astype(np.int32)
    cv2.polylines(vis, [proj], True, (0, 200, 255), 2)
    # project a light grid so distortion is visible
    for gx in np.linspace(0, fw, 7):
        line = cv2.perspectiveTransform(
            np.array([[[gx, 0], [gx, fh]]], np.float64), hmat)[0].astype(np.int32)
        cv2.line(vis, tuple(line[0]), tuple(line[1]), (80, 80, 80), 1)
    for gy in np.linspace(0, fh, 5):
        line = cv2.perspectiveTransform(
            np.array([[[0, gy], [fw, gy]]], np.float64), hmat)[0].astype(np.int32)
        cv2.line(vis, tuple(line[0]), tuple(line[1]), (80, 80, 80), 1)
    # draw the destination tie-points
    for i, p in enumerate(layout_pts):
        cv2.circle(vis, (int(p[0]), int(p[1])), 5, (0, 0, 255), -1)
        cv2.putText(vis, str(i + 1), (int(p[0]) + 6, int(p[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f"homography_{camera_key}_verify.jpg")
    cv2.imwrite(out, vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"[HOMO] verification overlay -> {out}")


def interactive(frame, layout):
    """Side-by-side click picker. Returns (cam_pts, layout_pts)."""
    Hh = 720  # display height
    fs = Hh / frame.shape[0]
    ls = Hh / layout.shape[0]
    fdisp = cv2.resize(frame, (int(frame.shape[1] * fs), Hh))
    ldisp = cv2.resize(layout, (int(layout.shape[1] * ls), Hh))
    gap = 20
    canvas0 = np.full((Hh, fdisp.shape[1] + gap + ldisp.shape[1], 3), 30, np.uint8)
    canvas0[:, :fdisp.shape[1]] = fdisp
    canvas0[:, fdisp.shape[1] + gap:] = ldisp
    split = fdisp.shape[1]
    cam_pts, layout_pts, expect = [], [], "cam"
    state = {"canvas": canvas0.copy()}

    def redraw():
        c = canvas0.copy()
        for i, p in enumerate(cam_pts):
            xy = (int(p[0] * fs), int(p[1] * fs))
            cv2.circle(c, xy, 5, (0, 255, 0), -1)
            cv2.putText(c, str(i + 1), (xy[0] + 5, xy[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for i, p in enumerate(layout_pts):
            xy = (int(p[0] * ls) + split + gap, int(p[1] * ls))
            cv2.circle(c, xy, 5, (0, 0, 255), -1)
            cv2.putText(c, str(i + 1), (xy[0] + 5, xy[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        msg = f"pairs:{min(len(cam_pts), len(layout_pts))}  click {'CAMERA (left)' if expect=='cam' else 'LAYOUT (right)'}   s=save u=undo q=quit"
        cv2.putText(c, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        state["canvas"] = c

    def on_mouse(event, x, y, flags, _):
        nonlocal expect
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < split and expect == "cam":
            cam_pts.append([x / fs, y / fs]); expect = "layout"
        elif x >= split + gap and expect == "layout":
            layout_pts.append([(x - split - gap) / ls, y / ls]); expect = "cam"
        redraw()

    redraw()
    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        cv2.imshow("calibrate", state["canvas"])
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            cam_pts, layout_pts = [], []; break
        if k == ord("u"):
            if expect == "layout" and cam_pts:
                cam_pts.pop(); expect = "cam"
            elif layout_pts:
                layout_pts.pop(); expect = "layout"
            redraw()
        if k == ord("s") and len(cam_pts) >= 4 and len(cam_pts) == len(layout_pts):
            break
    cv2.destroyAllWindows()
    return cam_pts, layout_pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, help="camera_key e.g. S1_CAM1")
    ap.add_argument("--store", required=True, help="S1 or S2")
    ap.add_argument("--frame", required=True, help="a still frame from this camera")
    ap.add_argument("--layout", required=True, help="this store's layout image")
    ap.add_argument("--from-json", default=None, help="matched pairs JSON (headless)")
    ap.add_argument("--mm-per-px", type=float, default=None, help="per-store real scale")
    a = ap.parse_args()

    frame = cv2.imread(a.frame)
    layout = cv2.imread(a.layout)
    if frame is None or layout is None:
        sys.exit(f"cannot read frame/layout: {a.frame} | {a.layout}")

    if a.from_json:
        pairs = json.load(open(a.from_json))
        cam_pts, layout_pts = pairs["cam_pts"], pairs["layout_pts"]
    else:
        try:
            cam_pts, layout_pts = interactive(frame, layout)
        except cv2.error as e:
            sys.exit(f"interactive mode needs full opencv-python (display): {e}\n"
                     f"Use --from-json instead.")
    if len(cam_pts) < 4:
        sys.exit("need >=4 point pairs — nothing saved")

    data = H.save_homography(
        camera_key=a.camera, store=a.store,
        layout_image=os.path.basename(a.layout),
        layout_size=(layout.shape[1], layout.shape[0]),
        cam_size=(frame.shape[1], frame.shape[0]),
        cam_pts=cam_pts, layout_pts=layout_pts, mm_per_px=a.mm_per_px)
    render_verification(a.camera, frame, layout,
                        np.asarray(data["H"]), cam_pts, layout_pts)


if __name__ == "__main__":
    main()
