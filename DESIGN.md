# DESIGN.md — RetailIQ Store Intelligence

## 1. Problem

Turn raw CCTV footage from a 5-camera retail store into **live business
intelligence**: how many people are in the store, where they dwell, whether
they engage with products, whether they reach the billing counter, and when a
zone becomes crowded — all in real time, on a single CPU machine, with **zero
manual setup**.

The system is intentionally split into a **video-analysis layer** (the
detector) and a **serving/analytics layer** (the API + dashboard) so that the
expensive computer-vision work is decoupled from the lightweight,
always-available metrics surface.

---

## 2. High-Level Architecture

```
            ┌──────────────────────────────────────────────────────────┐
            │                     retailiq:latest                       │
            │              (one image, two running roles)               │
            └──────────────────────────────────────────────────────────┘

  DETECTOR  (run_all.py --no-show)                 API  (uvicorn main:app :8000)
  ─────────────────────────────────               ──────────────────────────────
  5 camera threads, one per CAM_n                  FastAPI app
        │                                          ├─ POST /event   (ingest)
        │  per frame:                              ├─ GET  /metrics  (KPIs)
        │   1. YOLOv8n  → person boxes             ├─ GET  /funnel   (journey)
        │   2. ByteTrack → per-cam track IDs       ├─ GET  /state    (raw store)
        │   3. GLOBAL_REID → global IDs   ──┐      ├─ GET  /health   (liveness)
        │   4. Zone polygon test            │      ├─ WS   /ws       (live push)
        │   5. StateMachine → events        │      └─ GET  /         (dashboard)
        │                                   │                 │
        └──── HTTP POST /event ────────────►│  in-memory `store` (single source
              (ENTRY/EXIT/DWELL/...)        │   of truth) updated per event
                                            │                 │
                                            └──── WebSocket ──►│
                                                               ▼
                                              Browser dashboard (index.html)
                                              live tiles, zone heat, funnel,
                                              event feed, crowding alerts
```

Both roles are built from **one Docker image**. The API role serves the
dashboard + analytics and stays up; the detector role runs the CV pipeline,
streams events to the API, and exits when the footage ends.

---

## 3. Components

### 3.1 Detector — `run_all.py` + `tracker/`
- **`run_all.py`** launches all 5 cameras, **each in its own thread**, all
  sharing one process so they can share a single re-identification model.
- **`video_processor.py`** is the per-camera pipeline:
  1. **YOLOv8n** (`yolov8n.pt`, CPU) detects people per frame.
  2. **ByteTrack** assigns *per-camera* track IDs.
  3. **`GLOBAL_REID`** maps per-camera IDs → **store-wide global IDs**.
  4. The bounding-box foot point is tested against **zone polygons**.
  5. **`StateMachine`** converts zone transitions into semantic events.
- Events are POSTed to the API at real video speed, so the dashboard animates
  as if watching live CCTV.

### 3.2 Cross-camera Re-Identification — `tracker/reid.py`
The hard problem: ByteTrack numbers people independently per camera (person is
`#42` in CAM_1, `#7` in CAM_2), which would **double-count** the same body.
`GLOBAL_REID` solves this with **two-pass matching**:
- **Pass 1 — spatial-temporal handoff:** if a person vanished from one camera
  0.5–8s ago and a new person appears in another with reasonable similarity
  (>0.50), it's the same person — *a body cannot teleport*. Timing compensates
  for identical-clothing ambiguity.
- **Pass 2 — strict appearance match:** with no temporal context, fall back to
  a stricter HSV-histogram threshold (0.82) to avoid false merges.

This single shared model is **the** reason metrics dedupe correctly across
overlapping camera views.

### 3.3 Behaviour State Machine — `tracker/state_machine.py`
Per global ID, tracks the current zone and emits events on transitions:
- `ENTRY` / `EXIT` (door-line crossing on the gate camera),
- `DWELL` (time spent in a zone),
- `RE_ENTRY` (a known body reappears nearby within 30s),
- `STAFF_DETECTED` (present ≥ 90s ≈ 65% of a 2-min clip ⇒ staff, not shopper).
- Guards against phantom exits: stepping off a polygon onto uncovered floor is
  **not** treated as leaving the store.

### 3.4 Zone configuration — `tracker/zones_CAM_*.json`
Zones are **data, not code**. `zone_config.py` loads polygons at runtime from
per-camera JSON. Adding a camera = adding a JSON file; re-drawing zones =
editing JSON (via `zone_picker.py`). No Python changes, nothing hardcoded.

### 3.5 API + state — `api/main.py`
A FastAPI app with one in-memory `store` dict as the **single source of
truth**. It ingests events on `POST /event`, recomputes derived metrics, and
pushes updates to all connected dashboards over WebSocket.

### 3.6 Dashboard — `dashboard/index.html`
A single-page UI that opens a WebSocket to `/ws` and renders live tiles, the
conversion funnel, per-zone occupancy, the event feed, and crowding banners.

---

## 4. Event Types (the detector → API contract)

| Event | Emitted when | Drives |
|---|---|---|
| `ZONE_SNAPSHOT` | every frame, per camera: `{zone: [global_id,…]}` | live occupancy, people-in-store, queue depth, crowding alerts |
| `ENTRY` / `EXIT` | door-line crossing (gate cam CAM_3) | `total_entries` / `total_exits` (conversion denominators) |
| `DWELL` | time accumulated in a zone | avg dwell, engagement, unique-visitor confirmation |
| `RE_ENTRY` | known body reappears nearby | visitor confirmation |
| `STAFF_DETECTED` | present ≥ 90s | excludes staff from customer metrics |
| `OCCLUSION_STATS` | per-camera detection quality | observability (`occlusion_rate`) |
| `ALERT` / `ALERT_CLEAR` | zone crosses crowding threshold | banner / queue alert |

---

## 5. Key Design Decisions

### 5.1 Single source of truth
All derived numbers (`people_in_store`, `queue_depth`, `conversion_rate`, …)
come from **one place**: the merged `ZONE_SNAPSHOT`. Because the live billing
count and the conversion rate are derived from the *same* snapshot, they can
never disagree on the dashboard.

### 5.2 Dedupe by **union of global IDs**, not sum of counts
Zone occupancy is computed as the **set union** of global IDs per zone across
all cameras, then counted — so a person standing in an area covered by two
overlapping cameras is counted **once**. This is what stopped
`unique_visitors` from ballooning to ~45–50 for a handful of real shoppers.

### 5.3 Two-source unique-visitor counting
Door entries (CAM_3) miss anyone already inside when the clip starts. So a
visitor is also confirmed via **≥2 qualifying DWELL events (≥5s in a real
shopping zone)**. The `≥2` rule filters out re-ID ghost IDs, edge detections,
and staff passing through. `unique_visitors = max(confirmed IDs, peak
simultaneous occupancy)` — a robust lower bound.

### 5.4 Customer floor vs back-of-house
Storage / treatment zones (CAM_4) are excluded from customer metrics, so a
staffer restocking the back room never inflates engagement or occupancy.

### 5.5 Zones as JSON, model on CPU
- Zones are **externalised to JSON** (no hardcoded geometry).
- **CPU-only PyTorch + YOLOv8n** keeps the image small and runs anywhere with
  no GPU — the right trade-off for a deployable demo.

### 5.6 One image, two services (staggered start)
Both roles share `retailiq:latest`. Compose builds it **once** (on `api`) and
the `detector` reuses the tag — building the same heavy image twice in parallel
overloaded the build engine. The detector waits on the API's healthcheck
(`depends_on: service_healthy`) so it never streams into a server that isn't up.

### 5.7 Zero-setup, with optional full footage
The detector resolves each camera's video in priority order:
1. `$VIDEO_DIR/CAM_n.mp4` — operator-mounted full footage (`./data/videos/`),
2. bundled `data/sample/CAM_n.mp4` — short clips **baked into the image**.

So `docker compose up` **always** produces live events with no external files
or configuration, while the full CCTV footage is used automatically when
mounted — no rebuild required.

---

## 6. Deployment & Runtime

```
docker compose up
```
1. Build `retailiq:latest` once (Python 3.12-slim, OpenCV libs, CPU torch,
   requirements, app + weights + samples).
2. Start `api` on port 8000; healthcheck polls `/health` until healthy.
3. Start `detector` once the API is healthy; it runs the 5-camera pipeline,
   streams events, then exits 0 when the clips end.
4. Open **http://127.0.0.1:8000** for the live dashboard.

Footage source is swappable at runtime via the read-only `./data/videos`
volume mount — no image rebuild.

---

## 7. Observability

- **Metrics:** `GET /metrics` exposes the full business KPI set judges
  validate; `GET /funnel` exposes the customer-journey funnel; `GET /state`
  dumps the raw store; `GET /health` is liveness (also the container
  healthcheck).
- **Detection quality:** `OCCLUSION_STATS` surfaces a per-camera and combined
  `occlusion_rate`, so degraded detection is visible rather than hidden.
- **Logs:** each camera thread logs lifecycle and per-event activity, ending
  with a per-camera summary (frames processed, entries/exits, staff, dwell).

---

## 8. Metric Definitions

| Metric | Definition |
|---|---|
| `people_in_store` | unique global IDs currently on the customer floor (deduped across cameras, excludes outside + back-of-house) |
| `peak_people_in_store` | max simultaneous floor occupancy ever recorded |
| `unique_visitors` | `max(confirmed visitor IDs, peak occupancy)` |
| `total_entries` / `total_exits` | cumulative door crossings (gate cam) |
| `avg_dwell_sec` | rolling average dwell over recent samples |
| `engagement_rate` | engaged IDs ÷ visitors (capped 100%) |
| `conversion_rate` | billing-zone IDs ÷ visitors (capped 100%) — daily KPI |
| `billing_active` | people at the counter **right now** — live ops |
| `queue_depth` / `queue_alert` | live billing occupancy / crowding flag |

---

## 9. Limitations & Future Work

- **In-memory state:** metrics reset on API restart. A persistence layer
  (SQLite/Redis) would enable history and multi-replica serving.
- **Appearance re-ID** uses HSV histograms; a learned embedding model would
  improve cross-camera matching under lighting changes.
- **CPU YOLOv8n** favours speed over accuracy; a larger model or GPU would
  raise detection quality on crowded frames.
- **Single process detector:** horizontal scale (one worker per camera) would
  suit a larger store, coordinated through the shared re-ID service.
