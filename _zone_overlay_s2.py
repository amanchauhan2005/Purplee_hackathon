import cv2, os, json, numpy as np
ROOT = r"C:\Users\AMAN CHAUHAN\OneDrive\Desktop\purplee_hackathon"
OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
S2 = r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2"
CAMS = {"S2_zone": "zone.mp4", "S2_billing": "billing_area.mp4",
        "S2_entry1": "entry 1.mp4", "S2_entry2": "entry 2.mp4"}
COLORS = [(0,200,255),(0,255,120),(255,120,0),(200,0,255),(0,120,255)]
cells = []
for cam, fname in CAMS.items():
    cap = cv2.VideoCapture(os.path.join(S2, fname)); n = cap.get(7) or 0
    cap.set(1, int(n * 0.4)); ok, fr = cap.read(); cap.release()
    img = cv2.resize(fr, (540, 608)) if ok else np.zeros((608, 540, 3), np.uint8)
    zones = json.load(open(os.path.join(ROOT, "tracker", f"zones_{cam}.json")))["zones"]
    ov = img.copy()
    for i, (name, pts) in enumerate(zones.items()):
        poly = np.array(pts, np.int32); c = COLORS[i % len(COLORS)]
        cv2.fillPoly(ov, [poly], c); cv2.polylines(img, [poly], True, c, 2)
    img = cv2.addWeighted(ov, 0.30, img, 0.70, 0)
    for i, (name, pts) in enumerate(zones.items()):
        cx = int(np.mean([p[0] for p in pts])); cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(img, name, (cx-58, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 2)
        cv2.putText(img, name, (cx-58, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 1)
    cv2.rectangle(img, (0, 590), (540, 608), (0,0,0), -1)
    cv2.putText(img, cam, (6, 604), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
    cells.append(img)
montage = np.hstack([np.vstack([cells[0], cells[2]]), np.vstack([cells[1], cells[3]])])
cv2.imwrite(os.path.join(OUT, "S2_zones_overlay.jpg"), montage, [cv2.IMWRITE_JPEG_QUALITY, 85])
print("saved S2_zones_overlay.jpg")
