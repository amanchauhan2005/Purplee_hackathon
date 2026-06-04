"""
run_all.py — Launch all 5 CCTV cameras simultaneously in real-time.

Usage:
    python run_all.py              # headless (no windows) — for production
    python run_all.py --show       # opens one OpenCV window per camera

How it works:
    Each camera runs in its own thread.
    All threads share one GLOBAL_REID singleton (thread-safe).
    Each thread sends events to the FastAPI server at real video speed.
    The dashboard updates live via WebSocket as events arrive.

Start order:
    1.  cd api && uvicorn main:app --host 0.0.0.0 --port 8000
    2.  python run_all.py
    3.  Open http://127.0.0.1:8000 in your browser
"""

import sys
import os
import time
import threading
import argparse

# ── Make tracker importable ────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tracker"))
from video_processor import process_video, CAMERA_CONFIGS


# ──────────────────────────────────────────────────────────────
# Per-camera thread wrapper
# ──────────────────────────────────────────────────────────────
def run_camera(camera_id: str, show_video: bool, results: dict):
    print(f"[RUNNER] ▶  {camera_id} starting...")
    try:
        process_video(camera_id=camera_id, show_video=show_video)
        results[camera_id] = "done"
    except Exception as exc:
        results[camera_id] = f"ERROR: {exc}"
        print(f"[RUNNER] ✗  {camera_id} crashed: {exc}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Run all CCTV cameras in parallel")
    parser.add_argument("--no-show", action="store_true",
                        help="Run headless — no OpenCV windows (faster). "
                             "By default every camera opens a live window.")
    parser.add_argument("--cams", nargs="*", default=None,
                        help="Specific cameras to run, e.g. --cams S1_CAM1 S1_CAM3")
    parser.add_argument("--store", choices=["S1", "S2"], default=None,
                        help="Run only one store's cameras (S1 or S2). "
                             "Stores are independent — usually run one at a time.")
    args = parser.parse_args()

    cameras   = args.cams if args.cams else list(CAMERA_CONFIGS.keys())
    if args.store:
        cameras = [c for c in cameras if c.startswith(args.store + "_")]
        if not cameras:
            print(f"[RUNNER] No cameras for store {args.store}"); sys.exit(1)
    show      = not args.no_show   # videos shown by default; --no-show = headless
    results   = {}
    # API base is env-configurable so the detector container can reach the
    # "api" service (http://api:8000); defaults to localhost for local runs.
    api_base  = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

    print("=" * 60)
    print(f"  RetailIQ — Multi-Camera Runner")
    print(f"  Cameras  : {cameras}")
    print(f"  Mode     : {'DISPLAY' if show else 'HEADLESS (real-time, no windows)'}")
    print(f"  API      : {api_base}")
    print(f"  Dashboard: {api_base}/dashboard/index.html")
    print("=" * 60)
    print()

    # ── Validate that API is up before starting cameras ────────
    import requests
    for attempt in range(1, 31):
        try:
            r = requests.get(f"{api_base}/health", timeout=2)
            if r.status_code == 200:
                print(f"[RUNNER] ✓  API is up — starting cameras...\n")
                break
        except Exception:
            pass
        if attempt == 30:
            print(f"[RUNNER] ✗  API not reachable at {api_base}")
            print("[RUNNER]    Start the API first:")
            print("[RUNNER]    cd api && uvicorn main:app --host 0.0.0.0 --port 8000")
            sys.exit(1)
        print(f"[RUNNER]    Waiting for API... ({attempt}/30)")
        time.sleep(2)

    # ── Launch one thread per camera ───────────────────────────
    threads = []
    for i, cam_id in enumerate(cameras):
        t = threading.Thread(
            target=run_camera,
            args=(cam_id, show, results),
            daemon=True,
            name=cam_id,
        )
        threads.append(t)
        t.start()
        # Stagger by 0.8s so YOLO models don't all initialise at once
        # (avoids RAM spike and GPU contention at startup)
        if i < len(cameras) - 1:
            time.sleep(0.8)

    print(f"\n[RUNNER] All {len(threads)} cameras started.")
    print("[RUNNER] Dashboard → http://127.0.0.1:8000/dashboard/index.html")
    print("[RUNNER] Metrics   → http://127.0.0.1:8000/metrics")
    print("[RUNNER] Press Ctrl+C to stop.\n")

    # ── Wait for all threads ───────────────────────────────────
    try:
        while any(t.is_alive() for t in threads):
            # Print a live heartbeat every 30 s so the terminal
            # doesn't look frozen during long recordings
            time.sleep(30)
            alive = [t.name for t in threads if t.is_alive()]
            if alive:
                print(f"[RUNNER] Still running: {alive}")

    except KeyboardInterrupt:
        print("\n[RUNNER] Ctrl+C — stopping all cameras...")

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    for cam_id, status in results.items():
        icon = "✓" if status == "done" else "✗"
        print(f"  {icon}  {cam_id}: {status}")
    print("=" * 60)


if __name__ == "__main__":
    main()
