"""One-off: trim short, downscaled sample clips for the bundled Docker demo.
Writes data/sample/CAM_1.mp4 .. CAM_5.mp4 (~20s, 640x480 each)."""
import os, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, "data", "sample")
os.makedirs(OUT, exist_ok=True)

SRC = r"D:\downloads\CCTV Footage-20260529T160731Z-3-00144614ea\CCTV Footage"
CAMS = {f"CAM_{n}": os.path.join(SRC, f"CAM {n}.mp4") for n in range(1, 6)}

W, H, SECONDS = 640, 480, 20

for cam, src in CAMS.items():
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"{cam}: cannot open source"); continue
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_frames = int(fps * SECONDS)
    out_path = os.path.join(OUT, f"{cam}.mp4")
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    written = 0
    while written < n_frames:
        ret, frame = cap.read()
        if not ret:
            break
        vw.write(cv2.resize(frame, (W, H)))
        written += 1
    cap.release(); vw.release()
    mb = os.path.getsize(out_path) / 1e6
    print(f"{cam}: {written} frames -> {out_path}  ({mb:.1f} MB)")
print("done")
