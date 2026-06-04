"""Grid the Store 2 camera frames at the 540x608 canvas the pipeline uses,
so zones can be drawn in the right coordinate space."""
import cv2, os, numpy as np

OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
S2 = r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2"
CAMS = {
    "S2_zone":    "zone.mp4",
    "S2_billing": "billing_area.mp4",
    "S2_entry1":  "entry 1.mp4",
    "S2_entry2":  "entry 2.mp4",
}
W, H = 540, 608
cells = []
for name, fname in CAMS.items():
    cap = cv2.VideoCapture(os.path.join(S2, fname))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.4))
    ok, fr = cap.read(); cap.release()
    img = cv2.resize(fr, (W, H)) if ok else np.zeros((H, W, 3), np.uint8)
    for x in range(0, W + 1, 60):
        cv2.line(img, (x, 0), (x, H), (0, 255, 255), 1)
        cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for y in range(0, H + 1, 60):
        cv2.line(img, (0, y), (W, y), (0, 255, 255), 1)
        cv2.putText(img, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    cv2.rectangle(img, (0, H - 18), (W, H), (0, 0, 0), -1)
    cv2.putText(img, name, (6, H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cells.append(img)
    cv2.imwrite(os.path.join(OUT, name + "_grid.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
montage = np.hstack([np.vstack([cells[0], cells[2]]), np.vstack([cells[1], cells[3]])])
cv2.imwrite(os.path.join(OUT, "S2_zone_grid.jpg"), montage, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("saved S2 grids + montage", montage.shape)
