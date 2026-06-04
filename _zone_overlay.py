"""Draw the first-pass Store 1 zones onto 640x360 frames to eyeball placement."""
import cv2, os, json, numpy as np

ROOT = r"C:\Users\AMAN CHAUHAN\OneDrive\Desktop\purplee_hackathon"
OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
S1 = r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1"
CAMS = {
    "S1_CAM1": os.path.join(S1, "CAM 1 - zone.mp4"),
    "S1_CAM2": os.path.join(S1, "CAM 2 - zone.mp4"),
    "S1_CAM3": os.path.join(S1, "CAM 3 - entry.mp4"),
    "S1_CAM5": os.path.join(S1, "CAM 5 - billing.mp4"),
}
COLORS = [(0,200,255),(0,255,120),(255,120,0),(200,0,255),(0,120,255),(255,200,0)]
cells = []
for cam, path in CAMS.items():
    cap = cv2.VideoCapture(path)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.4))
    ok, fr = cap.read(); cap.release()
    img = cv2.resize(fr, (640, 360)) if ok else np.zeros((360,640,3),np.uint8)
    zones = json.load(open(os.path.join(ROOT,"tracker",f"zones_{cam}.json")))["zones"]
    overlay = img.copy()
    for i,(name,pts) in enumerate(zones.items()):
        poly = np.array(pts, np.int32)
        c = COLORS[i % len(COLORS)]
        cv2.fillPoly(overlay, [poly], c)
        cv2.polylines(img, [poly], True, c, 2)
    img = cv2.addWeighted(overlay, 0.30, img, 0.70, 0)
    for i,(name,pts) in enumerate(zones.items()):
        cx = int(np.mean([p[0] for p in pts])); cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(img, name, (cx-55, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 2)
        cv2.putText(img, name, (cx-55, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)
    cv2.rectangle(img,(0,342),(640,360),(0,0,0),-1)
    cv2.putText(img, cam, (6,356), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
    cells.append(img)
montage = np.vstack([np.hstack([cells[0],cells[1]]), np.hstack([cells[2],cells[3]])])
outp = os.path.join(OUT,"S1_zones_overlay.jpg")
cv2.imwrite(outp, montage, [cv2.IMWRITE_JPEG_QUALITY,85])
print("saved", outp)
