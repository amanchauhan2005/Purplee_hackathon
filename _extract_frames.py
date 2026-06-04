import cv2, os

OUT = os.path.join(os.environ.get("TEMP", "."), "store_frames")
os.makedirs(OUT, exist_ok=True)

VIDEOS = {
    "S1_CAM1_zone":    r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1\CAM 1 - zone.mp4",
    "S1_CAM2_zone":    r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1\CAM 2 - zone.mp4",
    "S1_CAM3_entry":   r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1\CAM 3 - entry.mp4",
    "S1_CAM5_billing": r"D:\downloads\Store 1-20260602T101818Z-3-001ec38db8\Store 1\CAM 5 - billing.mp4",
    "S2_zone":         r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2\zone.mp4",
    "S2_billing":      r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2\billing_area.mp4",
    "S2_entry1":       r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2\entry 1.mp4",
    "S2_entry2":       r"D:\downloads\Store 2-20260602T101819Z-3-001099f208 (1)\Store 2\entry 2.mp4",
}

for name, path in VIDEOS.items():
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"{name}: CANNOT OPEN")
        continue
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur    = frames / fps if fps else 0
    # grab one frame ~35% into the clip (skip black intros, catch activity)
    target = int(frames * 0.35) if frames else int(fps * 8)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    if ok:
        scale = 960.0 / frame.shape[1] if frame.shape[1] > 960 else 1.0
        if scale != 1.0:
            frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)))
        out = os.path.join(OUT, name + ".jpg")
        cv2.imwrite(out, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        print(f"{name}: {w}x{h} {fps:.1f}fps {dur:.0f}s -> {out}")
    else:
        print(f"{name}: read failed")
    cap.release()

print("OUT_DIR=" + OUT)
