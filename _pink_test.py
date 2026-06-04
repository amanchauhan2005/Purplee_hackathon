import cv2, os, numpy as np

OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
FRAMES = {
    "S2_billing": os.path.join(OUT, "S2_billing.jpg"),  # has a pink staffer
    "S2_zone":    os.path.join(OUT, "S2_zone.jpg"),     # customer in cream (negative)
    "S1_CAM2":    os.path.join(OUT, "S1_CAM2_zone.jpg"),# Store 1 (mostly black) compare
}

# Candidate Purplle pink/magenta windows in OpenCV HSV (H:0-179).
# Magenta/fuchsia sits ~150; we also catch a little red-pink wrap.
RANGES = [((140, 70, 80), (172, 255, 255))]

for name, path in FRAMES.items():
    img = cv2.imread(path)
    if img is None:
        print(f"{name}: missing"); continue
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in RANGES:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    # clean speckle
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    frac = float(mask.mean() / 255.0)
    # overlay: dim image, paint pink pixels bright green so they pop
    vis = (img * 0.35).astype(np.uint8)
    vis[mask > 0] = (0, 255, 0)
    outp = os.path.join(OUT, name + "_pinkmask.jpg")
    cv2.imwrite(outp, vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"{name}: pink_fraction={frac*100:.2f}%  -> {outp}")
