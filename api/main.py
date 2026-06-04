import json, time, os, logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from typing import Optional
from collections import defaultdict

# Canonical events.jsonl writer — the mandatory submission deliverable.
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import event_log
import compare

# ── Observability: structured logging to stdout ──────────────
# Operational telemetry (for engineers) — distinct from the business metrics
# the dashboard shows (for store managers). Logs go to stdout so they are
# captured by `docker compose logs` and any log aggregator.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
log = logging.getLogger("retailiq.api")

# Optional process/host resource metrics (CPU, memory, threads).
try:
    import psutil
    _PROC = psutil.Process()
    _PROC.cpu_percent(None)        # prime: first call always returns 0.0
except Exception:                  # psutil missing → degrade gracefully
    psutil = None
    _PROC = None

# Prometheus metrics — scraped at /prometheus by the Prometheus server.
try:
    from prometheus_client import (
        Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST,
    )
    PROM = True
    M_REQUESTS = Counter(
        "retailiq_http_requests_total", "Total HTTP requests",
        ["method", "path", "status"])
    M_LATENCY = Histogram(
        "retailiq_http_request_duration_seconds", "HTTP request latency (s)",
        ["method", "path"])
    M_ERRORS = Counter(
        "retailiq_http_errors_total", "HTTP 5xx / unhandled exceptions",
        ["method", "path"])
    M_EVENTS = Counter(
        "retailiq_events_ingested_total", "CV events ingested", ["event_type"])
    # Gauges refreshed at scrape time (saturation + freshness + a couple SLIs).
    G_WS          = Gauge("retailiq_ws_connections", "Active dashboard websockets")
    G_CPU         = Gauge("retailiq_process_cpu_percent", "Process CPU percent")
    G_MEM         = Gauge("retailiq_process_memory_bytes", "Process RSS memory (bytes)")
    G_THREADS     = Gauge("retailiq_process_threads", "Process thread count")
    G_EVENT_AGE   = Gauge("retailiq_last_event_age_seconds",
                          "Seconds since the last ingested event (pipeline freshness)")
    G_PEOPLE      = Gauge("retailiq_people_in_store", "Live people-in-store (business SLI)")
    G_QUEUE       = Gauge("retailiq_queue_depth", "Live billing queue depth (business SLI)")
except Exception:                  # prometheus_client missing → degrade gracefully
    PROM = False

# Absolute path to the dashboard dir, resolved from THIS file's location, so
# the server works no matter what the current working directory is (local,
# Docker, or wherever uvicorn is launched from).
DASHBOARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dashboard")
DASHBOARD_INDEX = os.path.join(DASHBOARD_DIR, "index.html")

app = FastAPI(title="Retail Intelligence API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.mount("/dashboard", StaticFiles(directory=DASHBOARD_DIR), name="dashboard")

# ── Operational telemetry counters (exposed via /system and /health) ──
OBS = {
    "start_time":      time.time(),
    "events_ingested": 0,
    "events_by_type":  {},     # {event_type: count}
    "last_event_ts":   None,
    "ws_connects":     0,
    "ws_disconnects":  0,
}


@app.middleware("http")
async def access_log(request: Request, call_next):
    """Log + record Prometheus metrics for every HTTP request (latency,
    traffic, errors — the golden signals). The per-frame /event firehose is
    logged at DEBUG to avoid flooding INFO. The /prometheus scrape itself is
    not measured."""
    path = request.url.path
    method = request.method
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        dur = time.perf_counter() - start
        log.exception("%s %s -> 500 (%.1f ms)", method, path, dur * 1000)
        if PROM and path != "/prometheus":
            M_ERRORS.labels(method, path).inc()
            M_REQUESTS.labels(method, path, "500").inc()
            M_LATENCY.labels(method, path).observe(dur)
        raise
    dur = time.perf_counter() - start
    level = logging.DEBUG if path == "/event" else logging.INFO
    log.log(level, "%s %s -> %d (%.1f ms)",
            method, path, response.status_code, dur * 1000)
    if PROM and path != "/prometheus":
        M_REQUESTS.labels(method, path, str(response.status_code)).inc()
        M_LATENCY.labels(method, path).observe(dur)
        if response.status_code >= 500:
            M_ERRORS.labels(method, path).inc()
    return response


@app.on_event("startup")
def _startup():
    log.info("RetailIQ API starting (psutil=%s)", "on" if _PROC else "off")
    try:
        event_log.reset()              # fresh events.jsonl per run
        log.info("events.jsonl reset → %s", event_log.path())
    except Exception:
        log.exception("events.jsonl reset failed")

# ============================================================
# PER‑STORE STATE DESIGN (replaced the single blended store dict)
#
# Each store gets its own isolated state dict, keyed by store_id
# (ST1008 / ST1076). The camera_id prefix (S1_ / S2_) determines
# which store an event belongs to.
#
# people_in_store  → derived from ZONE_SNAPSHOT (union of IDs across zones)
# total_entries    → cumulative ENTRY events from gate cameras
# total_exits      → cumulative EXIT events from gate cameras
# queue_depth      → sum of billing zone counts from ZONE_SNAPSHOT
# ============================================================

STORE_IDS = ["ST1008", "ST1076"]
DEFAULT_STORE = "ST1008"
STORE_NAMES = {"ST1008": "Store 1 — Brigade Road", "ST1076": "Store 2 — Indiranagar"}

OUTSIDE_ZONE_NAMES = {"Outside", "Entrance_Threshold"}
BACKROOM_ZONES = {"Storage_Area", "PMU_Treatment_Area", "PMU_Doorway"}
NON_FLOOR_ZONES = OUTSIDE_ZONE_NAMES | BACKROOM_ZONES
ALERT_THRESHOLD = 3

PRODUCT_ZONES = {
    "Back_Wall_Shelves","Back_Wall_Aisle","Nail_Counter",
    "Front_Wall_Shelves","FOH_Center","Makeup_Island",
    "Accessories_Display","FOH_Passage","FOH_Exit_Path"
}
BILLING_ZONES = {"Cash_Counter_Desk","Counter_Queue"}
ENGAGEMENT_ZONES = {
    "FOH_Center","Back_Wall_Aisle","Nail_Counter",
    "Makeup_Island","Accessories_Display",
    "Front_Wall_Shelves","Back_Wall_Shelves",
}


def _get_store_id(camera_id: str) -> str:
    """Map camera_id prefix (S1_/S2_) to a store_id (ST1008/ST1076)."""
    s = (camera_id or "")[:2]
    if s == "S1":
        return "ST1008"
    if s == "S2":
        return "ST1076"
    return "ST0000"


def _make_store():
    """Factory: return a fresh per-store state dict."""
    return {
        "total_entries":    0,
        "total_exits":      0,
        "unique_visitors":  0,
        "total_staff":      0,
        "people_in_store":  0,
        "avg_dwell_sec":    0.0,
        "engagement_rate":  0.0,
        "conversion_rate":  0.0,
        "queue_alert":      False,
        "queue_depth":      0,
        "alert_zones":      {},
        "zone_counts":      {},
        "zone_dwell_avg":   {},
        "camera_stats":     {},
        "recent_events":    [],
        "occlusion_rate":       0.0,
        "occlusion_per_cam":    {},
        "_occ_cam_total":       {},
        "_occ_cam_occluded":    {},
        "peak_people_in_store": 0,
        "_dwell_samples":   [],
        "_engaged_ids":     [],
        "_billing_ids":     [],
        "_cam_snapshots":   {},
        "_seen_ids":        set(),
        "_staff_ids":       set(),
        "_alerted":         set(),
        "_id_dwell_count":  {},
    }


stores: dict[str, dict] = {sid: _make_store() for sid in STORE_IDS}


class ConnectionManager:
    def __init__(self):
        self.store_conns: dict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, ws, store_id: str):
        await ws.accept()
        self.store_conns[store_id].append(ws)
        OBS["ws_connects"] += 1
        log.info("WS connect — store=%s (%d active)", store_id, len(self.store_conns[store_id]))

    def disconnect(self, ws):
        for sid, conns in self.store_conns.items():
            if ws in conns:
                conns.remove(ws)
                OBS["ws_disconnects"] += 1
                log.info("WS disconnect — store=%s (%d remaining)", sid, len(conns))
                break

    async def broadcast(self, data, store_id: str):
        msg = json.dumps(data)
        dead = []
        for ws in self.store_conns.get(store_id, []):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.store_conns.get(store_id, []):
                self.store_conns[store_id].remove(ws)

manager = ConnectionManager()


class Event(BaseModel):
    event:        str
    id:           Optional[int]   = None
    old_id:       Optional[int]   = None
    zone:         Optional[str]   = None
    new_zone:     Optional[str]   = None
    duration_sec: Optional[float] = None
    queue_depth:  Optional[int]   = None
    limit:        Optional[int]   = None
    camera_id:    Optional[str]   = None
    is_staff:     Optional[bool]  = False
    zones:        Optional[dict]  = None   # for ZONE_SNAPSHOT
    timestamp:    Optional[float] = None
    # ── canonical-schema enrichment (carried through to events.jsonl) ──
    feet_x:       Optional[float] = None   # → zone_hotspot_x
    feet_y:       Optional[float] = None   # → zone_hotspot_y
    gender:       Optional[str]   = None
    age:          Optional[int]   = None
    age_bucket:   Optional[str]   = None
    group_id:     Optional[str]   = None
    group_size:   Optional[int]   = None
    is_face_hidden: Optional[bool] = None
    # OCCLUSION_STATS fields — were silently dropped before (not declared),
    # so occlusion_rate always computed from 0. Declared now → they survive.
    occlusion_rate:    Optional[float] = None
    total_detections:  Optional[int]   = None
    occluded_count:    Optional[int]   = None


@app.post("/event")
async def receive_event(event: Event):
    evt = event.dict()
    evt["timestamp"] = evt.get("timestamp") or time.time()
    cam = event.camera_id or "UNKNOWN"

    # ── Route to per-store state ─────────────────────────────
    store_id = _get_store_id(cam)
    if store_id not in stores:
        stores[store_id] = _make_store()
    store = stores[store_id]

    # ── Mandatory deliverable: append to events.jsonl in canonical schema ──
    try:
        event_log.log_internal_event(evt)
    except Exception:
        log.exception("events.jsonl write failed")

    # ── operational telemetry: ingest counters ──
    OBS["events_ingested"] += 1
    OBS["events_by_type"][event.event] = OBS["events_by_type"].get(event.event, 0) + 1
    OBS["last_event_ts"] = time.time()
    if PROM:
        M_EVENTS.labels(event.event).inc()

    if cam not in store["camera_stats"]:
        store["camera_stats"][cam] = {"entries":0,"exits":0,"alerts":0}

    # ── ZONE_SNAPSHOT — real-time zone occupancy ──────────────
    if event.event == "ZONE_SNAPSHOT" and event.zones is not None:
        store["_cam_snapshots"][cam] = event.zones

        merged_ids = {}
        for snap in store["_cam_snapshots"].values():
            for z, ids in snap.items():
                merged_ids.setdefault(z, set()).update(ids)
        store["zone_counts"] = {z: len(ids) for z, ids in merged_ids.items()}

        inside_ids = set()
        for z, ids in merged_ids.items():
            if z not in NON_FLOOR_ZONES:
                inside_ids.update(ids)
        store["people_in_store"] = len(inside_ids)

        store["peak_people_in_store"] = max(
            store["peak_people_in_store"],
            store["people_in_store"]
        )

        for z, ids in merged_ids.items():
            if z in BILLING_ZONES:
                for pid in ids:
                    if pid not in store["_billing_ids"]:
                        store["_billing_ids"].append(pid)

        store["unique_visitors"] = max(
            len(store["_seen_ids"]),
            store["peak_people_in_store"]
        )

        store["queue_depth"] = sum(
            store["zone_counts"].get(z, 0) for z in BILLING_ZONES
        )

        crowded = {
            z: c for z, c in store["zone_counts"].items()
            if c >= ALERT_THRESHOLD and z not in NON_FLOOR_ZONES
        }
        store["alert_zones"]  = crowded
        store["queue_alert"]  = len(crowded) > 0
        newly_crowded = set(crowded) - store["_alerted"]
        new_alert_events = []
        for z in newly_crowded:
            alert_evt = {
                "event":       "ALERT",
                "zone":        z,
                "queue_depth": crowded[z],
                "limit":       ALERT_THRESHOLD,
                "camera_id":   "STORE",
                "timestamp":   evt["timestamp"],
            }
            new_alert_events.append(alert_evt)
            store["recent_events"].insert(0, alert_evt)
        store["recent_events"] = store["recent_events"][:25]
        store["_alerted"] = set(crowded)

        total = max(store["total_entries"], store["unique_visitors"], 1)
        store["engagement_rate"] = round(
            min(len(store["_engaged_ids"]) / total * 100, 100.0), 1)
        store["conversion_rate"] = round(
            min(len(store["_billing_ids"]) / total * 100, 100.0), 1)

        await manager.broadcast({
            "type":            "ZONE_UPDATE",
            "store_id":        store_id,
            "zone_counts":     store["zone_counts"],
            "queue_depth":     store["queue_depth"],
            "people_in_store": store["people_in_store"],
            "conversion_rate": store["conversion_rate"],
            "queue_alert":     store["queue_alert"],
            "alert_zones":     store["alert_zones"],
            "new_alerts":      new_alert_events,
        }, store_id)
        return {"status": "ok"}

    if event.id is not None and not event.is_staff:
        if event.event == "ENTRY":
            store["_seen_ids"].add(event.id)

        elif (event.event == "DWELL"
              and (event.duration_sec or 0) >= 5.0
              and event.zone in ENGAGEMENT_ZONES):
            cnt = store["_id_dwell_count"].get(event.id, 0) + 1
            store["_id_dwell_count"][event.id] = cnt
            if cnt >= 2:
                store["_seen_ids"].add(event.id)

        store["unique_visitors"] = max(
            len(store["_seen_ids"]),
            store["peak_people_in_store"]
        )

    if event.event == "ENTRY" and not event.is_staff:
        store["total_entries"] += 1
        store["camera_stats"][cam]["entries"] += 1

    elif event.event == "EXIT":
        store["total_exits"] += 1
        store["camera_stats"][cam]["exits"] += 1

    elif event.event == "DWELL" and not event.is_staff:
        if (event.duration_sec and event.duration_sec > 0.5
                and event.zone not in BACKROOM_ZONES):
            store["_dwell_samples"].append(event.duration_sec)
            samples = store["_dwell_samples"][-200:]
            store["_dwell_samples"] = samples
            store["avg_dwell_sec"]  = round(sum(samples)/len(samples), 2)
            z = event.zone or "unknown"
            store["zone_dwell_avg"].setdefault(z, [])
            store["zone_dwell_avg"][z].append(event.duration_sec)

        if (event.zone in PRODUCT_ZONES
                and (event.duration_sec or 0) >= 5
                and event.id is not None
                and event.id not in store["_engaged_ids"]):
            store["_engaged_ids"].append(event.id)

        if (event.id is not None
                and (event.zone in BILLING_ZONES
                     or event.new_zone in BILLING_ZONES)
                and event.id not in store["_billing_ids"]):
            store["_billing_ids"].append(event.id)

    elif event.event == "STAFF_DETECTED":
        if event.id is not None:
            store["_staff_ids"].add(event.id)
            store["total_staff"] = len(store["_staff_ids"])
            store["_seen_ids"].discard(event.id)
            store["unique_visitors"] = max(
                len(store["_seen_ids"]),
                store["peak_people_in_store"]
            )

    elif event.event == "OCCLUSION_STATS":
        cam_rate  = event.occlusion_rate   or 0.0
        cam_total = event.total_detections or 0
        cam_occ   = event.occluded_count   or 0

        store["occlusion_per_cam"][cam] = cam_rate

        store["_occ_cam_total"][cam]    = cam_total
        store["_occ_cam_occluded"][cam] = cam_occ
        grand_total = sum(store["_occ_cam_total"].values())
        grand_occ   = sum(store["_occ_cam_occluded"].values())
        if grand_total > 0:
            store["occlusion_rate"] = round(grand_occ / grand_total * 100, 1)

    elif event.event == "ALERT":
        store["queue_alert"] = True
        store["camera_stats"][cam]["alerts"] += 1

    elif event.event == "ALERT_CLEAR":
        store["queue_alert"] = False

    elif event.event == "RE_ENTRY":
        pass

    engaged  = len(store["_engaged_ids"])
    billing  = len(store["_billing_ids"])
    visitors = store["unique_visitors"]
    total    = max(store["total_entries"], visitors, 1)
    store["engagement_rate"] = round(min(engaged / total * 100, 100.0), 1)
    store["conversion_rate"] = round(min(billing / total * 100, 100.0), 1)

    zone_dwell_avg = {
        z: round(sum(v[-50:])/len(v[-50:]),1)
        for z, v in store["zone_dwell_avg"].items() if v
    }

    clean = {k:v for k,v in evt.items() if not k.startswith("_") and k != "zones"}
    store["recent_events"].insert(0, clean)
    store["recent_events"] = store["recent_events"][:25]

    await manager.broadcast({
        "type":           "STATE_UPDATE",
        "store_id":       store_id,
        "store":          {k:v for k,v in store.items() if not k.startswith("_")},
        "zone_dwell_avg": zone_dwell_avg,
        "latest_event":   clean
    }, store_id)
    return {"status": "ok"}


@app.get("/state")
def get_state(store_id: str = DEFAULT_STORE):
    s = stores.get(store_id) or stores.get(DEFAULT_STORE) or _make_store()
    return {"store_id": store_id, **{k:v for k,v in s.items() if not k.startswith("_")}}


@app.get("/compare")
def get_compare():
    """Per-store KPI comparison — merges historical events.jsonl data with live
    API state (so both 'total entries from start' and 'who's in store right now'
    appear side by side)."""
    result = compare.compute_comparison()
    result["live"] = {}
    for sid in STORE_IDS:
        s = stores.get(sid)
        if s is None:
            continue
        result["live"][sid] = {
            "people_in_store":      s["people_in_store"],
            "peak_people_in_store": s["peak_people_in_store"],
            "queue_depth":          s["queue_depth"],
            "queue_alert":          s["queue_alert"],
            "avg_dwell_sec":        s["avg_dwell_sec"],
            "occlusion_rate":       s["occlusion_rate"],
            "cameras_active":       len(s["camera_stats"]),
            "zone_count":           len(s["zone_counts"]),
        }
    return result


@app.get("/compare-view")
def compare_view():
    return FileResponse(os.path.join(DASHBOARD_DIR, "compare.html"))


@app.get("/metrics")
def get_metrics(store_id: str = DEFAULT_STORE):
    """All business metrics — per-store."""
    s = stores.get(store_id) or stores.get(DEFAULT_STORE) or _make_store()
    zone_dwell_avg = {
        z: round(sum(v[-50:])/len(v[-50:]),1)
        for z,v in s["zone_dwell_avg"].items() if v
    }
    billing_now = s["queue_depth"]
    return {
        "store_id":             store_id,
        "total_entries":        s["total_entries"],
        "total_exits":          s["total_exits"],
        "unique_visitors":      s["unique_visitors"],
        "total_staff":          s["total_staff"],
        "peak_people_in_store": s["peak_people_in_store"],
        "people_in_store":      s["people_in_store"],
        "avg_dwell_sec":        s["avg_dwell_sec"],
        "engagement_rate":      s["engagement_rate"],
        "conversion_rate":      s["conversion_rate"],
        "billing_active":       billing_now,
        "queue_depth":          s["queue_depth"],
        "queue_alert":          s["queue_alert"],
        "alert_zones":          s["alert_zones"],
        "occlusion_rate":       s["occlusion_rate"],
        "occlusion_per_cam":    s["occlusion_per_cam"],
        "zone_counts":          s["zone_counts"],
        "zone_dwell_avg":       zone_dwell_avg,
        "camera_stats":         s["camera_stats"],
    }


@app.get("/funnel")
def get_funnel(store_id: str = DEFAULT_STORE):
    """Customer journey funnel — per-store."""
    s = stores.get(store_id) or stores.get(DEFAULT_STORE) or _make_store()
    visitors = max(s["unique_visitors"], s["total_entries"], 1)
    engaged  = len(s["_engaged_ids"])
    billing  = len(s["_billing_ids"])
    return {
        "store_id": store_id,
        "funnel": [
            {"stage": "Visited Store",
             "count": visitors, "pct": "100%"},
            {"stage": "Browsed Products (>5s in shopping zone)",
             "count": engaged,
             "pct":   f"{round(min(engaged/visitors*100,100),1)}%"},
            {"stage": "Reached Billing Counter",
             "count": billing,
             "pct":   f"{round(min(billing/visitors*100,100),1)}%"},
        ],
        "unique_visitors":  visitors,
        "conversion_rate":  s["conversion_rate"],
        "engagement_rate":  s["engagement_rate"],
        "drop_off_rate":    round(100 - s["conversion_rate"], 1),
    }


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket, store_id: str = DEFAULT_STORE):
    if store_id not in stores:
        store_id = DEFAULT_STORE
    s = stores[store_id]
    await manager.connect(websocket, store_id)
    await websocket.send_text(json.dumps({
        "type":"STATE_UPDATE",
        "store_id": store_id,
        "store":{k:v for k,v in s.items() if not k.startswith("_")},
        "latest_event":None
    }))
    try:
        while True: await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.get("/")
def root(): return FileResponse(DASHBOARD_INDEX)

@app.get("/health")
def health():
    """Liveness + lightweight readiness. Also used by the container healthcheck.
    `last_event_age_sec` lets you tell whether the detector is actively
    streaming (small) or has finished/stalled (large/None)."""
    last_age = (round(time.time() - OBS["last_event_ts"], 1)
                if OBS["last_event_ts"] else None)
    return {
        "status":             "running",
        "uptime_sec":         round(time.time() - OBS["start_time"], 1),
        "connections":        sum(len(c) for c in manager.store_conns.values()),
        "events_ingested":    OBS["events_ingested"],
        "last_event_age_sec": last_age,
    }


@app.get("/system")
def system():
    """Operational telemetry: process resource usage + ingest stats.
    Separate from /metrics (business KPIs) — this endpoint is for engineers
    and ops, answering 'is the system healthy?' rather than 'what's happening
    in the store?'."""
    last_age = (round(time.time() - OBS["last_event_ts"], 1)
                if OBS["last_event_ts"] else None)
    info = {
        "status":               "running",
        "uptime_sec":           round(time.time() - OBS["start_time"], 1),
        "ws_connections":       sum(len(c) for c in manager.store_conns.values()),
        "ws_total_connects":    OBS["ws_connects"],
        "ws_total_disconnects": OBS["ws_disconnects"],
        "events_ingested":      OBS["events_ingested"],
        "events_by_type":       OBS["events_by_type"],
        "last_event_age_sec":   last_age,
    }
    if _PROC is not None:
        with _PROC.oneshot():
            info["process_cpu_percent"] = _PROC.cpu_percent(None)
            info["process_memory_mb"]   = round(_PROC.memory_info().rss / 1e6, 1)
            info["process_threads"]     = _PROC.num_threads()
        info["host_cpu_percent"] = psutil.cpu_percent(None)
        vm = psutil.virtual_memory()
        info["host_memory_percent"] = vm.percent
    else:
        info["note"] = "psutil not installed — resource metrics unavailable"
    return info


@app.get("/prometheus")
def prometheus_metrics():
    """Prometheus exposition endpoint (scraped by the Prometheus server).
    Kept separate from /metrics, which serves business KPIs as JSON."""
    if not PROM:
        return PlainTextResponse(
            "prometheus_client not installed\n", status_code=501)
    all_conns = sum(len(c) for c in manager.store_conns.values())
    G_WS.set(all_conns)
    G_EVENT_AGE.set(time.time() - OBS["last_event_ts"] if OBS["last_event_ts"] else -1)
    total_people = sum(s.get("people_in_store", 0) for s in stores.values())
    total_queue  = sum(s.get("queue_depth", 0) for s in stores.values())
    G_PEOPLE.set(total_people)
    G_QUEUE.set(total_queue)
    if _PROC is not None:
        with _PROC.oneshot():
            G_CPU.set(_PROC.cpu_percent(None))
            G_MEM.set(_PROC.memory_info().rss)
            G_THREADS.set(_PROC.num_threads())
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
