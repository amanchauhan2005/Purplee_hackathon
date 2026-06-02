# CHOICES.md — Engineering Decisions & Trade-offs

This document records the **why** behind the system: the options considered, the
trade-offs weighed, and what we'd revisit with more time. (DESIGN.md covers the
*what*; this covers the *why*.)

---

## 1. Detection model: YOLOv8n on CPU

**Decision:** YOLOv8n (`yolov8n.pt`, the *nano* model) running CPU-only.

**Alternatives considered:** larger YOLO variants (s/m/l), GPU inference.

**Why:** the deliverable must run **anywhere with one command, no GPU**. Nano is
the smallest/fastest YOLOv8 and keeps real-time-ish throughput on a CPU while
processing 5 camera threads. Larger models raise accuracy on crowded frames but
need a GPU to stay real-time and bloat the image.

**Trade-off:** lower recall on small/occluded/distant people. We mitigate this
with tracking + Re-ID (a missed frame is recovered by the tracker) and surface
the cost via an `occlusion_rate` metric instead of hiding it.

**Revisit:** GPU + YOLOv8m for a production store with dense crowds.

---

## 2. Tracking: ByteTrack (per camera)

**Decision:** ByteTrack for per-camera multi-object tracking.

**Why:** it's built into ultralytics, fast on CPU, and robust to brief
occlusions because it also associates low-confidence boxes. It gives stable
*per-camera* IDs, which is the foundation the cross-camera layer builds on.

**Trade-off:** IDs are only stable *within* one camera — the same person gets a
different ID in each camera. That gap is closed in §3.

---

## 3. Cross-camera identity: custom 2-pass Re-ID (vs deep Re-ID vs homography)

**Decision:** a custom `GLOBAL_REID` using **spatial-temporal handoff** (a body
can't teleport between cameras in <8s) as the primary cue, plus an **HSV-colour
histogram** as the secondary cue.

**Alternatives considered:**
- **Deep Re-ID embeddings** (a CNN appearance model): most accurate, but adds a
  heavy model + inference cost on CPU, and needs training/weights.
- **Homography to a shared floor plan** (see §11) — match by physical position.

**Why this:** it's lightweight (no extra model), runs on CPU, and the
temporal-handoff trick specifically defeats the "everyone wears a black shirt"
failure mode that pure colour matching can't. It produces correctly **deduped**
store-wide counts today, with zero calibration.

**Trade-off:** appearance matching via HSV histograms is weaker than a learned
embedding under lighting changes, and there's no true geometric notion of "same
floor location." We accept ~10–15% Re-ID error and design metrics to be robust
to it (see §5).

---

## 4. Zones as JSON, not hardcoded

**Decision:** each camera's zone polygons live in `zones_CAM_n.json`, loaded at
runtime by `zone_config.py`. `zone_picker.py` writes them.

**Why:** changing a zone or adding a camera is a **data** change, not a code
change. Nothing geometric is hardcoded — easier to audit, retune, and extend.

**Trade-off:** zones are defined **per camera in pixel space**, so they must be
re-drawn for each view and don't share a common coordinate system (the problem
homography in §11 would solve).

---

## 5. Metrics designed to be robust to Re-ID error

**Decision:** never trust a single signal. Key examples:
- **Dedupe by union of global IDs per zone**, not by summing per-camera counts —
  so overlapping camera views can't double-count one body.
- **Two-source unique-visitor counting:** door entries (CAM_3) *plus* "≥2
  qualifying DWELL events (≥5s in a real shopping zone)", then
  `unique_visitors = max(confirmed IDs, peak occupancy)`.
- **Staff exclusion** (present ≥90s) and **back-of-house exclusion** so staff
  never inflate customer metrics.

**Why:** raw CV output is noisy. These rules turn noisy detections into stable
business numbers and stop the unique-visitor count from ballooning.

**Trade-off:** more domain rules to maintain; thresholds (5s, ≥2 events, 90s)
are tuned to ~2-minute clips and would need adjustment for very different
footage.

---

## 6. Serving: FastAPI + WebSocket (vs polling, vs heavier frameworks)

**Decision:** FastAPI for the API, a WebSocket (`/ws`) to push live updates.

**Why:** FastAPI is async, fast, and gives typed request validation (Pydantic
`Event` model) almost for free. A **WebSocket push** means the dashboard updates
the instant an event lands — no constant polling, lower latency, less load.

**Trade-off:** WebSocket state is held in-process, so it doesn't survive an API
restart and won't fan out across multiple replicas without a shared broker.

---

## 7. State: single in-memory `store` dict (vs database)

**Decision:** one in-memory `store` dict as the single source of truth; all
derived KPIs recomputed from it.

**Why:** it's the simplest thing that makes every number **consistent** (the
live billing count and the conversion rate come from the *same* snapshot, so
they can't disagree). Zero infra, instant reads.

**Trade-off:** **metrics reset on API restart** and there's no history.

**Revisit:** add SQLite/Redis for persistence + historical trends + multi-replica
serving.

---

## 8. Packaging: one image, two services, staggered start

**Decision:** a single `retailiq:latest` image; Compose builds it **once** (on
`api`) and the `detector` reuses the tag. The detector waits on the API's
healthcheck before starting.

**Why:** the API and detector share all the same code/deps, so one image is
simpler and smaller than two. Building the same heavy image twice in parallel
overloaded the build engine (we hit an engine crash doing exactly that), so we
build once. The healthcheck gate (`depends_on: service_healthy`) prevents the
detector from streaming into an API that isn't up yet.

**Trade-off:** the two roles can't be versioned/deployed independently — fine at
this scale.

---

## 9. Image footprint: CPU-only torch + mounted footage

**Decision:** keep the image light by (a) installing **CPU-only PyTorch** from
the CPU wheel index, (b) **mounting full CCTV footage at runtime** instead of
baking it in (`.dockerignore` excludes `data/videos/`), and (c) excluding
`venv/`, caches, and dev scripts from the build context.

**Why:** GPU torch + full footage would make the image huge. CPU torch is much
smaller and footage is data, not code — it belongs on a volume.

**Trade-off:** we *do* bake in `yolov8n.pt` (~6.5 MB) and ~38 MB of short sample
clips, deliberately — so `docker compose up` produces live events with **zero
setup** (see §10). Light image vs. zero-setup demo: we chose zero-setup.

---

## 10. Zero-setup by default, full footage optional

**Decision:** the detector resolves each camera's video in priority order:
`./data/videos/CAM_n.mp4` (mounted full footage) → bundled `data/sample/CAM_n.mp4`.

**Why:** a reviewer can run `docker compose up` and **immediately** see live
events with no files to download or configure, while the full footage is used
automatically when mounted — no rebuild.

**Trade-off:** default demo runs on short, downscaled clips, so numbers are
illustrative until the full footage is mounted.

---

## 11. Future work: homography to a shared store coordinate system

**Status: not implemented — documented as the planned next step.**

**Idea:** compute one **homography matrix per camera** mapping its image plane
onto a single bird's-eye floor plan (`store_layout.png`), so every camera shares
**one global store coordinate system**. Zones would be drawn **once** on the
floor plan and projected into each camera automatically.

**Why it's worth doing:**
- **Stronger Re-ID:** match people by **physical floor position** instead of
  appearance — defeats the identical-clothing problem geometrically and removes
  most cross-camera double-counting at the source.
- **Single zone definition** for the whole store instead of per-camera pixel
  polygons (directly fixes the limitation noted in §4).
- **Real distances:** true metres enable an accurate **store-wide heatmap**,
  real walking paths, and crowding by actual distance — not pixels (pixels near
  the camera ≠ pixels far away).
- **One global view** of occupancy instead of merging 5 per-camera states.

**Why we deferred it:**
- **Calibration overhead:** ≥4 image↔floor correspondence points per camera,
  redone whenever a camera moves; needs an accurate, to-scale floor plan.
- **Ground-plane assumption:** homography is exact only for points on the floor,
  so person height/occlusion introduces error.
- The current Re-ID approach already yields **working, deduped metrics** with no
  calibration, so the marginal accuracy gain didn't justify the build time
  against higher-certainty deliverables (docs, tests, observability).

**Plan:** start with a **single-camera** homography to render a floor-plan
heatmap as a showcase, then extend to all five and fold position into Re-ID.

---

## 12. Observability: business telemetry vs. operational telemetry

**Decision (in progress):** treat the **dashboard/`/metrics`** as *business*
telemetry (for a store manager) and add a separate layer of *operational*
telemetry (for engineers) via structured logging.

**Why:** the dashboard answers "what's happening in the store"; it does **not**
answer "is the system healthy?" Those are different audiences and the latter is
what production observability means.

**Planned operational telemetry:**
- **CV pipeline:** model load, per-camera FPS/frames/detections, occlusion,
  **video-open failures**, thread crashes.
- **API logic:** each event ingested (type/camera), validation rejects,
  per-event-type counters.
- **WebSocket:** connect/disconnect, active connection count, broadcast failures.
- **Resources:** process CPU%, memory, thread count (via `psutil`), sampled and
  exposed on a `/system` endpoint + logged.
- **Health:** enrich `/health` with uptime, "last event seen N s ago", queue
  sizes.
- **Format:** Python `logging` with levels to **stdout**, so `docker compose
  logs` is the trace.

**Trade-off / current state:** today the system uses informal `print()`-based
error/warning messages (e.g. "Cannot open video", "No zones found"). Migrating
to structured `logging` is the next observability task and moves this row from
Partial → Comprehensive.
