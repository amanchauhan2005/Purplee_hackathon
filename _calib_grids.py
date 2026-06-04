"""Grid the Store 1 layout + CAM5/CAM1 frames so tie-points can be read off."""
import cv2, os, numpy as np

OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
S1 = r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1"
LAYOUT = os.path.join(S1, "Store 1 - layout.png")

def grid(img, step, color=(0, 200, 255)):
    h, w = img.shape[:2]
    for x in range(0, w + 1, step):
        cv2.line(img, (x, 0), (x, h), color, 1)
        cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    for y in range(0, h + 1, step):
        cv2.line(img, (0, y), (w, y), color, 1)
        cv2.putText(img, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img

# Layout (native 1538x788) with 100px grid
lay = cv2.imread(LAYOUT)
print("layout native size:", lay.shape[1], "x", lay.shape[0])
layg = grid(lay.copy(), 100)
cv2.imwrite(os.path.join(OUT, "S1_layout_grid.jpg"), layg, [cv2.IMWRITE_JPEG_QUALITY, 88])

# CAM5 (billing) and CAM1 (back wall) frames at 640x360 with 80px grid
for cam, fname in [("S1_CAM5", "CAM 5 - billing.mp4"), ("S1_CAM1", "CAM 1 - zone.mp4")]:
    cap = cv2.VideoCapture(os.path.join(S1, fname))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.4))
    ok, fr = cap.read(); cap.release()
    img = cv2.resize(fr, (640, 360))
    img = grid(img, 80)
    cv2.imwrite(os.path.join(OUT, f"{cam}_grid.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved layout + CAM grids")
