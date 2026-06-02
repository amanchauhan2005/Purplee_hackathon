import cv2
import numpy as np
import sys
import os

FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

# ============================================================
# PER-CAMERA CONFIG
# Zone names + colors + video path + entry line settings
# ============================================================
CAMERA_CONFIGS = {
    "CAM_1": {
        "video":           r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 1.mp4",
        "entry_direction": "none",
        "entry_line_x":    0,
        "entry_line_y":    0,
        "bottleneck_limit": 3,
        "zones": ["Back_Wall_Shelves", "Back_Wall_Aisle", "Nail_Counter", "FOH_Passage"],
        "colors": {
            "Back_Wall_Shelves": (0, 200, 255),
            "Back_Wall_Aisle":   (0, 255, 150),
            "Nail_Counter":      (255, 100, 200),
            "FOH_Passage":       (255, 200, 0),
        }
    },
    "CAM_2": {
        "video":           r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 2.mp4",
        "entry_direction": "none",
        "entry_line_x":    0,
        "entry_line_y":    0,
        "bottleneck_limit": 3,
        "zones": ["Front_Wall_Shelves", "FOH_Center", "Makeup_Island", "FOH_Exit_Path"],
        "colors": {
            "Front_Wall_Shelves": (0, 200, 255),
            "FOH_Center":         (0, 255, 150),
            "Makeup_Island":      (255, 100, 200),
            "FOH_Exit_Path":      (255, 200, 0),
        }
    },
    "CAM_3": {
        "video":           r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 3.mp4",
        "entry_direction": "right_to_left",
        "entry_line_x":    0,   # You will set this by clicking
        "entry_line_y":    0,
        "bottleneck_limit": 99,
        "zones": ["Inside_Store", "Entrance_Threshold", "Outside"],
        "colors": {
            "Inside_Store":       (0, 255, 100),
            "Entrance_Threshold": (0, 200, 255),
            "Outside":            (0, 0, 255),
        }
    },
    "CAM_4": {
        "video":           r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 4.mp4",
        "entry_direction": "none",
        "entry_line_x":    0,
        "entry_line_y":    0,
        "bottleneck_limit": 2,
        "zones": ["PMU_Treatment_Area", "Storage_Area", "PMU_Doorway"],
        "colors": {
            "PMU_Treatment_Area": (200, 0, 255),
            "Storage_Area":       (100, 100, 255),
            "PMU_Doorway":        (255, 200, 0),
        }
    },
    "CAM_5": {
        "video":           r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage\CAM 5.mp4",
        "entry_direction": "none",
        "entry_line_x":    0,
        "entry_line_y":    0,
        "bottleneck_limit": 3,
        "zones": ["Cash_Counter_Desk", "Counter_Queue", "Accessories_Display", "Counter_Aisle"],
        "colors": {
            "Cash_Counter_Desk":   (0, 0, 255),
            "Counter_Queue":       (0, 100, 255),
            "Accessories_Display": (255, 165, 0),
            "Counter_Aisle":       (0, 255, 200),
        }
    }
}

# State
clicked_points = []
all_zones      = {}
current_zone   = None
current_color  = (255, 255, 255)
frame_display  = None


def mouse_callback(event, x, y, flags, param):
    global clicked_points, frame_display
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        cv2.circle(frame_display, (x, y), 6, current_color, -1)
        cv2.putText(frame_display, str(len(clicked_points)),
                    (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1)
        if len(clicked_points) > 1:
            cv2.line(frame_display, clicked_points[-2], clicked_points[-1], current_color, 2)
        cv2.imshow("Zone Picker", frame_display)
        print(f"  [{len(clicked_points)}] ({x}, {y})")


def draw_instruction_bar(frame, text, color):
    """Draw a dark bar at top with instruction text"""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (FRAME_WIDTH, 38), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1)
    return frame


def draw_existing_zones(frame, zones_dict, colors_dict):
    """Draw all already-confirmed zones on the frame"""
    for zname, pts in zones_dict.items():
        col  = colors_dict.get(zname, (200, 200, 200))
        poly = np.array(pts, dtype=np.int32)
        # Semi-transparent fill
        overlay = frame.copy()
        cv2.fillPoly(overlay, [poly], col)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        # Border
        cv2.polylines(frame, [poly], True, col, 2)
        # Zone name label — filled chip
        lx, ly = pts[0]
        label  = zname.replace("_", " ")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(frame, (lx, ly - th - 6), (lx + tw + 8, ly + 2), col, -1)
        cv2.putText(frame, label, (lx + 4, ly - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    return frame


def pick_zones(camera_id):
    global clicked_points, all_zones, current_zone, current_color, frame_display

    cfg        = CAMERA_CONFIGS[camera_id]
    video_path = cfg["video"]
    zone_names = cfg["zones"]
    colors     = cfg["colors"]

    # Grab first frame from video
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print(f"[ERROR] Cannot open: {video_path}")
        return

    base_frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    all_zones  = {}

    cv2.namedWindow("Zone Picker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Zone Picker", FRAME_WIDTH, FRAME_HEIGHT)
    cv2.setMouseCallback("Zone Picker", mouse_callback)

    print(f"\n{'='*55}")
    print(f"  ZONE PICKER — {camera_id}")
    print(f"  Zones to define: {zone_names}")
    print(f"{'='*55}")

    for zone_name in zone_names:
        current_zone  = zone_name
        current_color = colors.get(zone_name, (255, 255, 255))
        clicked_points = []

        while True:
            frame_display = base_frame.copy()
            draw_existing_zones(frame_display, all_zones, colors)

            msg = (f"Drawing: [{zone_name.replace('_',' ')}]  "
                   f"Click corners (min 3)  |  ENTER=save  ESC=redo")
            draw_instruction_bar(frame_display, msg, current_color)

            # Show in-progress points
            if len(clicked_points) > 0:
                for i, pt in enumerate(clicked_points):
                    cv2.circle(frame_display, pt, 6, current_color, -1)
                    cv2.putText(frame_display, str(i+1),
                                (pt[0]+7, pt[1]-7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, current_color, 1)
                for i in range(1, len(clicked_points)):
                    cv2.line(frame_display, clicked_points[i-1],
                             clicked_points[i], current_color, 2)

            cv2.imshow("Zone Picker", frame_display)

            print(f"\n[ZONE] Defining: {zone_name}")
            print(f"  --> Click the corners of this zone on the image")
            print(f"  --> ENTER to confirm | ESC to redo")

            # Wait for user to finish clicking
            confirmed = False
            while True:
                key = cv2.waitKey(20) & 0xFF
                if key == 13 and len(clicked_points) >= 3:   # ENTER
                    confirmed = True
                    break
                elif key == 27:                               # ESC — redo
                    print(f"  [REDO] Clearing points for {zone_name}...")
                    clicked_points = []
                    break
                elif key == ord('q'):
                    print("[QUIT] Exiting without saving.")
                    cv2.destroyAllWindows()
                    return

            if confirmed:
                all_zones[zone_name] = clicked_points.copy()
                print(f"  [SAVED] {zone_name} = {clicked_points}")
                # Draw confirmed zone on base_frame permanently
                base_frame = frame_display.copy()
                break
            # else: loop again (redo)

    cv2.destroyAllWindows()

    # Save to JSON
    save_zone_config(all_zones, camera_id, cfg)
    return all_zones


def save_zone_config(zones, camera_id, cfg):
    import json
    json_path = os.path.join(os.path.dirname(__file__), f"zones_{camera_id}.json")
    data = {
        "_comment":         f"Zones for {camera_id} — set by zone_picker.py",
        "_camera":          camera_id,
        "entry_direction":  cfg.get("entry_direction", "none"),
        "entry_line_x":     cfg.get("entry_line_x", 0),
        "entry_line_y":     cfg.get("entry_line_y", 0),
        "bottleneck_limit": cfg.get("bottleneck_limit", 3),
        "zones": {
            name: [list(pt) for pt in pts]
            for name, pts in zones.items()
        }
    }
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n{'='*55}")
    print(f"  SAVED → zones_{camera_id}.json")
    print(f"  Zones: {list(zones.keys())}")
    print(f"  Run:   python video_processor.py {camera_id}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "CAM_3"

    if arg not in CAMERA_CONFIGS:
        print(f"[ERROR] Unknown camera: {arg}")
        print(f"  Valid options: {list(CAMERA_CONFIGS.keys())}")
        sys.exit(1)

    pick_zones(arg)
