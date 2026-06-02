import cv2
import sys
import os
import time
import numpy as np
import requests
from ultralytics import YOLO

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from zone_config import load_zones, FRAME_WIDTH, FRAME_HEIGHT
from state_machine import StateMachine
from reid import GLOBAL_REID   # Shared across all cameras

# ============================================================
# CAMERA CONFIG — FIX 4: Multi-camera support
#
# Each camera covers a different part of the store.
# We assign:
#   - A camera_id string (e.g. "CAM_1")
#   - An entry_line_y value: the Y pixel coordinate of the
#     virtual door line for THIS camera.
#     If a camera doesn't face the entrance, set it to 0
#     (means we skip entry line checking for that camera).
#
# HOW ENTRY LINE WORKS:
#   Imagine drawing a horizontal line across the door on
#   the video frame. Anyone whose feet go from ABOVE this
#   line to BELOW it = entering the store.
#   Anyone going BELOW → ABOVE = exiting.
#   This gives us accurate entry/exit counts.
# ============================================================
# ============================================================
# VIDEO SOURCE RESOLUTION
#
# Each camera's video is resolved at runtime in this order:
#   1. $VIDEO_DIR/CAM_n.mp4   — mounted full footage (Docker volume /
#                               local ./data/videos). Highest priority.
#   2. dev-machine full clip  — original local path (Windows dev box).
#   3. data/sample/CAM_n.mp4  — bundled short clip, always present, so
#                               `docker compose up` ALWAYS generates events.
# This makes the system run with zero setup in a container while still
# using the full footage when it's available.
# ============================================================
_HERE      = os.path.dirname(os.path.abspath(__file__))
_ROOT      = os.path.dirname(_HERE)
VIDEO_DIR  = os.getenv("VIDEO_DIR", os.path.join(_ROOT, "data", "videos"))
SAMPLE_DIR = os.path.join(_ROOT, "data", "sample")

_DEV_PATHS = {
    "CAM_1": r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 1.mp4",
    "CAM_2": r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 2.mp4",
    "CAM_3": r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 3.mp4",
    "CAM_4": r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 4.mp4",
    "CAM_5": r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 5.mp4",
}


def resolve_video(cam_id: str) -> str:
    p = os.path.join(VIDEO_DIR, f"{cam_id}.mp4")          # 1) mounted/full footage
    if os.path.exists(p):
        return p
    dev = _DEV_PATHS.get(cam_id)                           # 2) local dev full clip
    if dev and os.path.exists(dev):
        return dev
    return os.path.join(SAMPLE_DIR, f"{cam_id}.mp4")       # 3) bundled sample fallback


CAMERA_CONFIGS = {
    "CAM_1": {"path": resolve_video("CAM_1"), "entry_line_y": 120},
    "CAM_2": {"path": resolve_video("CAM_2"), "entry_line_y": 0},
    "CAM_3": {"path": resolve_video("CAM_3"), "entry_line_y": 0},
    "CAM_4": {"path": resolve_video("CAM_4"), "entry_line_y": 0},
    "CAM_5": {"path": resolve_video("CAM_5"), "entry_line_y": 0},
}

# API endpoint is env-configurable so the detector container can post to the
# "api" service (http://api:8000); defaults to localhost for local runs.
API_URL     = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/") + "/event"
# Only used when process_video is called DIRECTLY (python video_processor.py).
# run_all always passes show_video explicitly, and the container runs
# `run_all.py --no-show`, so no window is ever attempted in Docker.
SHOW_VIDEO  = os.getenv("SHOW_VIDEO", "1") == "1"
SKIP_FRAMES = 2   # Process every 2nd frame to save memory

# How often to send occlusion stats to the API (every N processed frames)
OCCLUSION_REPORT_EVERY = 30


# ============================================================
# HELPER — Compute IoU between two bounding boxes
# IoU > 0.30 = significant overlap = occlusion event
# ============================================================
def _iou(b1, b2):
    """Intersection over Union of two boxes (x1,y1,x2,y2)."""
    xi1 = max(b1[0], b2[0]);  yi1 = max(b1[1], b2[1])
    xi2 = min(b1[2], b2[2]);  yi2 = min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    if inter == 0:
        return 0.0
    area1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    area2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def count_occluded(boxes, iou_threshold=0.25):
    """
    Given list of bounding boxes in one frame, return how many
    persons are in an occlusion event (overlap > threshold).
    Each person counted at most once even if overlapping with multiple.
    """
    occluded = set()
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _iou(boxes[i], boxes[j]) > iou_threshold:
                occluded.add(i)
                occluded.add(j)
    return len(occluded)


# ============================================================
# HELPER — Zone detection (feet inside polygon?)
# zones dict is passed in — loaded from JSON, not hardcoded
# ============================================================
def get_zone_for_point(x, y, zones: dict):
    point = (float(x), float(y))
    for zone_name, polygon_pts in zones.items():
        polygon = np.array(polygon_pts, dtype=np.float32)
        result  = cv2.pointPolygonTest(polygon, point, False)
        if result >= 0:
            return zone_name
    return None


# ============================================================
# HELPER — Draw zones + entry line on frame
# ============================================================
def draw_overlay(frame, entry_line_x, entry_line_y, camera_id, zones: dict, cam_config: dict = None):
    # Colors auto-assigned per zone — no hardcoding needed
    color_palette = [
        (0, 255, 0), (255, 165, 0), (255, 200, 0),
        (0, 0, 255), (255, 0, 255), (0, 255, 255), (128, 0, 255)
    ]
    zone_colors = {
        name: color_palette[i % len(color_palette)]
        for i, name in enumerate(zones.keys())
    }

    # Draw zone polygons
    for zone_name, pts in zones.items():
        polygon = np.array(pts, dtype=np.int32)
        color   = zone_colors.get(zone_name, (200, 200, 200))
        cv2.polylines(frame, [polygon], isClosed=True, color=color, thickness=2)
        cv2.putText(frame, zone_name, pts[0],
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    # FIX 1: Draw the entry line — horizontal OR vertical
    entry_direction = cam_config.get("entry_direction", "none") if cam_config else "none"
    if entry_line_x > 0:
        # VERTICAL line for CAM_3 (side-on door view)
        cv2.line(frame, (entry_line_x, 0), (entry_line_x, FRAME_HEIGHT),
                 (255, 255, 255), 2)
        cv2.putText(frame, "ENTRY LINE (R->L=IN)", (entry_line_x + 5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    elif entry_line_y > 0:
        # HORIZONTAL line for top-down cameras
        cv2.line(frame, (0, entry_line_y), (FRAME_WIDTH, entry_line_y),
                 (255, 255, 255), 2)
        cv2.putText(frame, "-- ENTRY LINE --", (10, entry_line_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # Camera label top-right
    cv2.putText(frame, camera_id, (FRAME_WIDTH - 80, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return frame


# ============================================================
# HELPER — Send event to API (fire and forget)
# ============================================================
def send_event(event: dict):
    try:
        requests.post(API_URL, json=event, timeout=0.5)
    except Exception:
        pass


# ============================================================
# CORE PROCESSOR — Runs one camera feed
# ============================================================
def process_video(camera_id="CAM_1", video_path=None, entry_line_y=0, show_video=None):

    if video_path is None:
        config     = CAMERA_CONFIGS.get(camera_id, {})
        video_path = config.get("path", "")
        entry_line_y = config.get("entry_line_y", 0)

    print(f"\n[{camera_id}] Loading YOLOv8...")
    model = YOLO("yolov8n.pt")

    # Load zones dynamically from JSON (NOT hardcoded)
    zones, cam_config = load_zones(camera_id)
    entry_line_y = cam_config.get("entry_line_y", 0)
    entry_line_x = cam_config.get("entry_line_x", 0)

    # ── ROBUSTNESS: Zone-agnostic fallback ───────────────────────
    # If no zone JSON exists for this camera, we still count people
    # using a centre-frame virtual entry line (x = FRAME_WIDTH/2).
    # This ensures meaningful output even with unknown camera angles.
    if not zones:
        print(f"[{camera_id}] WARNING: No zones found — using centre-line fallback.")
        entry_line_x = FRAME_WIDTH // 2
        cam_config = {
            "entry_direction":  "right_to_left",
            "entry_line_x":     entry_line_x,
            "entry_line_y":     0,
            "bottleneck_limit": 3,
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[{camera_id}] ERROR: Cannot open {video_path}")
        return

    fps         = cap.get(cv2.CAP_PROP_FPS) or 25
    fps         = min(max(fps, 1), 120)
    frame_delay = int(1000 / fps)

    # Resolve show_video: per-call override → module-level default
    _show = show_video if show_video is not None else SHOW_VIDEO

    # Real-time throttle: seconds per processed frame
    # We skip SKIP_FRAMES-1 frames each cycle, so each processed frame
    # covers SKIP_FRAMES frame durations in wall-clock time
    _frame_interval = SKIP_FRAMES / fps

    print(f"[{camera_id}] FPS={fps:.0f} | interval={_frame_interval*1000:.0f}ms | "
          f"Zones={list(zones.keys())} | Entry X={entry_line_x} Y={entry_line_y}")
    if _show:
        print(f"[{camera_id}] Press Q=quit  P=pause")

    # Each camera has its OWN StateMachine instance
    brain = StateMachine(camera_id=camera_id)

    frame_count          = 0
    total_person_frames  = 0   # sum of persons detected across all processed frames
    occluded_frames      = 0   # sum of persons in occlusion state across all frames
    total_frames_with_people = 0  # frames that had at least 1 detection

    while True:
        _t0 = time.perf_counter()   # ← start of this frame cycle

        ret, frame = cap.read()
        if not ret:
            print(f"[{camera_id}] Video ended.")
            break

        frame_count += 1
        if frame_count % SKIP_FRAMES != 0:
            continue

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # ── YOLO + ByteTrack detection ──
        results = model.track(frame, persist=True, classes=[0], verbose=False)

        # ── Extract ID + feet position ──
        # detected_ids format changed: now a dict with zone AND feet coords
        # This is needed so state_machine can do entry line crossing check
        detected_ids = {}

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids   = results[0].boxes.id.cpu().numpy()

            # ── Occlusion tracking ───────────────────────────
            # Count how many persons are overlapping in this frame
            n_persons   = len(boxes)
            n_occluded  = count_occluded(boxes)   # persons with IoU > 0.30

            if n_persons > 0:
                total_frames_with_people += 1
                total_person_frames      += n_persons
                occluded_frames          += n_occluded

            for box, local_id in zip(boxes, ids):
                x1, y1, x2, y2 = box
                local_id = int(local_id)

                feet_x = int((x1 + x2) / 2)
                feet_y = int(y2)
                zone   = get_zone_for_point(feet_x, feet_y, zones)

                # ── CROSS-CAMERA ReID ──
                # Convert local ByteTrack ID → Global ID
                # Same person in CAM_1 and CAM_2 gets the SAME global_id
                global_id, is_new = GLOBAL_REID.get_global_id(
                    camera_id, local_id, frame, x1, y1, x2, y2
                )

                # Pass global_id to state machine (not local_id)
                detected_ids[global_id] = {
                    "zone":     zone,
                    "feet_x":   feet_x,
                    "feet_y":   feet_y,
                    "local_id": local_id
                }

                # Draw bounding box — orange=staff, yellow=customer
                person_data = brain.active_people.get(global_id, {})
                is_staff    = person_data.get("is_staff", False)
                box_color   = (0, 165, 255) if is_staff else (0, 255, 255)
                label_extra = " [STAFF]" if is_staff else ""

                cv2.rectangle(frame,
                              (int(x1), int(y1)), (int(x2), int(y2)),
                              box_color, 2)

                # Show global ID on the box so you can see cross-cam matching
                label = f"G:{global_id}(L:{local_id}){label_extra}"
                if zone:
                    label += f" | {zone}"
                cv2.putText(frame, label, (int(x1), int(y1) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, box_color, 1)

                # Feet dot
                cv2.circle(frame, (feet_x, feet_y), 5, (0, 0, 255), -1)

        # ── State machine update (FIX 1+2+3 happen inside here) ──
        events = brain.update(detected_ids, cam_config=cam_config)

        # ── Send events to API ──
        for event in events:
            # Silence ZONE_SNAPSHOT — fires every frame from every camera (too noisy)
            if event.get("event") != "ZONE_SNAPSHOT":
                print(f"[{camera_id}] {event['event']:12s} | "
                      f"id={event.get('id','—')} zone={event.get('zone','—')}")
            send_event(event)

        # ── Send occlusion stats every N frames ──────────────
        # Periodic report so the dashboard always has a fresh rate
        processed = frame_count // SKIP_FRAMES
        if processed % OCCLUSION_REPORT_EVERY == 0 and total_person_frames > 0:
            rate = round(occluded_frames / total_person_frames * 100, 1)
            send_event({
                "event":            "OCCLUSION_STATS",
                "camera_id":        camera_id,
                "occlusion_rate":   rate,           # % of person-detections that were occluded
                "occluded_count":   occluded_frames,
                "total_detections": total_person_frames,
                "timestamp":        time.time(),
            })

        if _show:
            frame = draw_overlay(frame, entry_line_x, entry_line_y, camera_id, zones, cam_config)
            customers = brain.customer_count()
            avg_dwell = brain.average_dwell_time()
            conv_rate = brain.conversion_rate()
            cv2.putText(frame, f"Customers: {customers}",
                        (10, FRAME_HEIGHT - 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, f"Avg Dwell: {avg_dwell}s",
                        (10, FRAME_HEIGHT - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, f"Conversion: {conv_rate}%",
                        (10, FRAME_HEIGHT - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2)
            cv2.putText(frame, f"Frame: {frame_count}",
                        (FRAME_WIDTH - 100, FRAME_HEIGHT - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
            cv2.imshow(f"Retail IQ — {camera_id}", frame)
            key = cv2.waitKey(1) & 0xFF   # non-blocking — throttle handled below
            if key == ord('q'):
                print(f"[{camera_id}] Quit by user.")
                break
            elif key == ord('p'):
                print(f"[{camera_id}] Paused — press any key...")
                cv2.waitKey(0)

        # ── Real-time throttle (applies whether SHOW_VIDEO or headless) ──
        # Ensures events reach the dashboard at the same pace as the real video,
        # not at full CPU speed which would flood the API in seconds.
        elapsed   = time.perf_counter() - _t0
        wait_for  = _frame_interval - elapsed
        if wait_for > 0:
            time.sleep(wait_for)

    cap.release()
    if _show:
        cv2.destroyAllWindows()

    print(f"\n[{camera_id}] DONE — {frame_count} frames processed")
    print(f"[{camera_id}] Total entries : {brain.total_entries}")
    print(f"[{camera_id}] Total exits   : {brain.total_exits}")
    print(f"[{camera_id}] Staff detected: {brain.staff_count}")
    print(f"[{camera_id}] Conversion    : {brain.conversion_rate()}%")
    print(f"[{camera_id}] Avg dwell     : {brain.average_dwell_time()}s")


# ============================================================
# RUN — pass camera ID or video path from command line
# Examples:
#   python video_processor.py CAM_1
#   python video_processor.py CAM_3
#   python video_processor.py "D:\my_video.mp4"
# ============================================================
if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "CAM_1"

    if arg in CAMERA_CONFIGS:
        # Run by camera name
        process_video(camera_id=arg)
    else:
        # Run with a direct video path
        process_video(camera_id="CUSTOM", video_path=arg, entry_line_y=0)
