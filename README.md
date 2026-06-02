# RetailIQ — Real-Time Store Intelligence

> **Hackathon submission** — multi-camera retail analytics on a single CPU, zero setup.

Turn raw multi-camera CCTV footage into **live store analytics** — unique visitors,
occupancy, dwell time, product engagement, billing conversion, crowding alerts, and
**AI-generated store insights** — from a **single `docker compose up`**, on CPU,
with **zero setup**.

The system is split into a **computer-vision detector** (YOLOv8 + tracking +
cross-camera re-identification) and a **FastAPI service** that ingests events,
computes business KPIs, and streams them to a live dashboard over WebSocket.

> 📐 Architecture: [`DESIGN.md`](DESIGN.md) &nbsp;•&nbsp; 🤔 Engineering decisions & trade-offs: [`CHOICES.md`](CHOICES.md)

---

## What makes this different

| Feature | Detail |
|---|---|
| **Cross-camera Re-ID** | The same person is counted **once** across all 5 cameras — no double-counting |
| **Zero calibration** | Spatial-temporal handoff + HSV appearance matching, no GPU, no training |
| **Business + ops separation** | Dashboard answers *"what's in the store?"*; `/system` + Grafana answer *"is the system healthy?"* |
| **AI Store Insights** | Live rule-engine panel interprets metrics in plain language (engagement, drop-off, queue alerts) |
| **One command** | `docker compose up` — sample footage baked in, no files to download |

---

## Quick start

```bash
docker compose up
```

Then open **http://127.0.0.1:8000** for the live dashboard.

That's it — short sample clips for all 5 cameras are bundled into the image, so
the system always produces live events with no files to download or configure.

To run on the **full CCTV footage** instead, drop `CAM_1.mp4 … CAM_5.mp4` into
`./data/videos/` (mounted read-only at runtime) and re-run — no rebuild needed.

---

## Endpoints

### Business telemetry (for store managers)
| Endpoint | Purpose |
|---|---|
| `GET /` | Live dashboard (WebSocket-driven) |
| `GET /metrics` | All business KPIs (occupancy, conversion, dwell, engagement, queue) |
| `GET /funnel` | Customer-journey funnel (visited → browsed → billing) |
| `GET /state` | Raw single-source-of-truth store snapshot |
| `WS /ws` | Live push channel the dashboard subscribes to |

### Operational telemetry (for engineers / ops) — **Observability**
| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness + uptime, connections, `last_event_age_sec` (also the container healthcheck) |
| `GET /system` | Process & host **CPU %, memory, threads**, event-ingest stats, WebSocket stats |

---

## Observability

Operational observability is treated as a **first-class concern, separate from
the business dashboard** — the dashboard answers *"what's happening in the
store?"*, while the observability layer answers *"is the system healthy?"*.

- **Structured logging to stdout** — Python `logging` with levels (set via
  `LOG_LEVEL`, default `INFO`), captured by `docker compose logs` and any log
  aggregator. No `print()` debugging.
- **HTTP access logs** — middleware logs every request's method, path, status
  code, and latency; unhandled exceptions are logged with a full stack trace.
- **WebSocket lifecycle** — connect/disconnect events and live/total connection
  counts.
- **Resource metrics** — `/system` exposes process **CPU %, RSS memory, thread
  count** and host CPU/memory via `psutil`.
- **Ingest metrics** — total events ingested, a per-event-type breakdown, and
  `last_event_age_sec` so you can tell at a glance whether the detector is
  actively streaming or has finished/stalled.
- **Health checks** — `/health` powers the Docker `healthcheck` and gates the
  detector's staggered start (`depends_on: service_healthy`).

- **Prometheus metrics** — `/prometheus` exposes request-latency **histograms**,
  error/request **counters**, and resource **gauges** (CPU, memory, threads,
  WS connections, pipeline freshness). Scraped by a bundled **Prometheus**
  server.
- **Grafana dashboards + alerts** — a pre-provisioned **golden-signals
  dashboard** and **alert rules** (p95 latency, error rate, CPU saturation,
  pipeline staleness) for proactive incident detection.

Try it:
```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/system
curl http://127.0.0.1:8000/prometheus     # Prometheus exposition format
docker compose logs -f api        # structured request + WS logs
docker compose logs -f detector   # per-camera CV pipeline logs
```

### Monitoring UIs (after `docker compose up`)
| URL | What |
|---|---|
| http://localhost:3000 | **Grafana** — "RetailIQ — Golden Signals & Observability" dashboard (anonymous viewer; admin/admin to edit) |
| http://localhost:9090 | **Prometheus** — targets, metrics explorer, alert rules |
| http://localhost:9090/alerts | Active alert rules (latency / errors / saturation / staleness) |

---

## Architecture at a glance

```
 5 cameras ─► YOLOv8n ─► ByteTrack ─► cross-camera Re-ID ─► zone test ─► state machine
                                                                              │ events
                                                                              ▼
                                                       FastAPI  POST /event ─► in-memory store
                                                                              │ WebSocket
                                                                              ▼
                                                          Live dashboard (http://127.0.0.1:8000)
```

- **One Docker image, two roles** — built once; the API serves analytics and
  stays up, the detector runs the CV pipeline and streams events.
- **Cross-camera Re-ID** dedupes the same person seen by overlapping cameras, so
  counts don't double.
- **Single source of truth** — every KPI is derived from one in-memory store, so
  the numbers never disagree.

Full details in [`DESIGN.md`](DESIGN.md).

---

## Tech stack

- **CV:** Ultralytics YOLOv8n, ByteTrack, OpenCV, custom 2-pass Re-ID (NumPy)
- **API:** FastAPI, Uvicorn, WebSockets, Pydantic
- **Observability:** Python `logging`, `psutil`
- **Packaging:** Docker, Docker Compose (CPU-only PyTorch)

---

## Project structure

```
api/main.py              FastAPI app: event ingest, KPIs, WebSocket, observability
run_all.py               Launches all 5 camera threads (the detector)
tracker/
  video_processor.py     Per-camera pipeline (detect → track → zones → events)
  reid.py                Cross-camera re-identification (spatial-temporal + colour)
  state_machine.py       Zone-transition → ENTRY/EXIT/DWELL/STAFF events
  zone_config.py         Loads per-camera zone polygons from JSON
  zones_CAM_*.json       Zone definitions (data, not code)
dashboard/index.html     Live single-page dashboard
data/sample/             Bundled short clips → zero-setup demo
docker-compose.yml       API + detector (staggered start via healthcheck)
Dockerfile               Single CPU-only image used by both services
DESIGN.md / CHOICES.md   Architecture and engineering-decision write-ups
```

---

## Future work

- **Homography to a shared store coordinate system** — map each camera onto one
  floor plan for geometric (position-based) Re-ID, a single store-wide zone
  definition, and a real-distance occupancy heatmap. (Rationale in
  [`CHOICES.md`](CHOICES.md) §11.)
- **Persistence** (SQLite/Redis) for historical trends and multi-replica serving.
- **Distributed tracing** across the detector → API path.
