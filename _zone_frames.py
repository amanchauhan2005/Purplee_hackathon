"""Grab a 640x360 frame from each Store 1 camera (the exact canvas the pipeline
detects on) with a coordinate grid, so zones can be drawn in the right space."""
import cv2, os, numpy as np

OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
S1 = r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1"
CAMS = {
    "S1_CAM1 (zone-back wall)":  os.path.join(S1, "CAM 1 - zone.mp4"),
    "S1_CAM2 (zone-makeup)":     os.path.join(S1, "CAM 2 - zone.mp4"),
    "S1_CAM3 (entry)":           os.path.join(S1, "CAM 3 - entry.mp4"),
    "S1_CAM5 (billing)":         os.path.join(S1, "CAM 5 - billing.mp4"),
}
W, H = 640, 360
cells = []
for name, path in CAMS.items():
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.4))
    ok, fr = cap.read(); cap.release()
    img = cv2.resize(fr, (W, H)) if ok else np.zeros((H, W, 3), np.uint8)
    # grid every 80px with labels
    for x in range(0, W + 1, 80):
        cv2.line(img, (x, 0), (x, H), (0, 255, 255), 1)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for y in range(0, H + 1, 80):
        cv2.line(img, (0, y), (W, y), (0, 255, 255), 1)
        cv2.putText(img, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    cv2.rectangle(img, (0, H - 18), (W, H), (0, 0, 0), -1)
    cv2.putText(img, name, (6, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cells.append(img)
top = np.hstack([cells[0], cells[1]])
bot = np.hstack([cells[2], cells[3]])
montage = np.vstack([top, bot])
outp = os.path.join(OUT, "S1_zone_grid.jpg")
cv2.imwrite(outp, montage, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("saved", outp, montage.shape)
