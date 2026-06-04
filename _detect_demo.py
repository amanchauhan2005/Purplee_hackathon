"""Proof-run: YOLOv8 person detection on the real Store 1 / Store 2 footage,
at the SAME per-store canvas the pipeline uses. Draws boxes + the red feet
point that feeds the zone test. Saves annotated frames."""
import cv2, os
from ultralytics import YOLO

ROOT = r"C:\Users\AMAN CHAUHAN\OneDrive\Desktop\purplee_hackathon"
OUT  = os.path.join(os.environ.get("TEMP", "."), "store_frames")
MODEL = os.path.join(ROOT, "yolov8n.pt")
S1 = r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1"
S2 = r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2"

CAMS = {
    "S1_CAM1_zone":    (os.path.join(S1, "CAM 1 - zone.mp4"),    (640, 360)),
    "S1_CAM2_zone":    (os.path.join(S1, "CAM 2 - zone.mp4"),    (640, 360)),
    "S1_CAM3_entry":   (os.path.join(S1, "CAM 3 - entry.mp4"),   (640, 360)),
    "S1_CAM5_billing": (os.path.join(S1, "CAM 5 - billing.mp4"), (640, 360)),
    "S2_entry1":       (os.path.join(S2, "entry 1.mp4"),         (540, 608)),
    "S2_entry2":       (os.path.join(S2, "entry 2.mp4"),         (540, 608)),
    "S2_zone":         (os.path.join(S2, "zone.mp4"),            (540, 608)),
    "S2_billing":      (os.path.join(S2, "billing_area.mp4"),    (540, 608)),
}

model = YOLO(MODEL)
print("model loaded:", MODEL)
for name, (path, canvas) in CAMS.items():
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.35))
    ok, fr = cap.read(); cap.release()
    if not ok:
        print(f"{name}: read fail"); continue
    frame = cv2.resize(fr, canvas)                 # exactly what the pipeline sees
    res = model(frame, classes=[0], verbose=False)[0]
    cnt = 0
    for b in res.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (int((x1 + x2) / 2), y2), 4, (0, 0, 255), -1)  # feet point
        cnt += 1
    vis = cv2.resize(frame, (int(canvas[0] * 1.6), int(canvas[1] * 1.6)))
    cv2.putText(vis, f"{name}  people={cnt}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    outp = os.path.join(OUT, name + "_detect.jpg")
    cv2.imwrite(outp, vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{name}: people={cnt} -> {outp}")
print("DONE")
