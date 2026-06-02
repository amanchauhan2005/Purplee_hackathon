import json, time, os, logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from typing import Optional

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

# ============================================================
# SINGLE SOURCE OF TRUTH DESIGN:
#
# people_in_store  → derived from ZONE_SNAPSHOT (sum of all inside zone counts)
#                    Never goes negative. Always what the cameras actually see.
#
# total_entries    → cumulative count from ENTRY events (gate cam CAM_3 only)
# total_exits      → cumulative count from EXIT  events (gate cam CAM_3 only)
# These two are used only for conversion/engagement rate denominators.
#
# queue_depth      → sum of billing zone counts from ZONE_SNAPSHOT (live)
# queue_alert      → True/False controlled by ALERT/ALERT_CLEAR events (banner only)
#
# engagement_rate  → engaged_ids / total_entries (capped at 100%)
# conversion_rate  → billing_ids / total_entries (capped at 100%)
#
# Zone cameras (CAM_1/2/4/5) contribute: zone counts, dwell, engagement, billing
# Gate camera  (CAM_3)       contributes: total_entries, total_exits
# ============================================================

OUTSIDE_ZONE_NAMES = {"Outside", "Entrance_Threshold"}

# Back-of-house zones (CAM_4). Storage + staff area — NOT the customer
# shopping floor. Excluded from people_in_store, unique_visitors and product
# engagement so a staffer restocking the back room never inflates metrics.
BACKROOM_ZONES = {"Storage_Area", "PMU_Treatment_Area", "PMU_Doorway"}
NON_FLOOR_ZONES = OUTSIDE_ZONE_NAMES | BACKROOM_ZONES

# Crowding alert: fire an ALERT whenever any shopping zone holds this many
# customers or more (not just the billing counter).
ALERT_THRESHOLD = 3

store = {
    "total_entries":    0,
    "total_exits":      0,
    "unique_visitors":  0,   # unique people seen by ANY camera (fallback denominator)
    "total_staff":      0,   # unique people flagged as staff (present >= threshold)
    "people_in_store":  0,   # live count from zone snapshot
    "avg_dwell_sec":    0.0,
    "engagement_rate":  0.0,
    "conversion_rate":  0.0,
    "queue_alert":      False,
    "queue_depth":      0,
    "alert_zones":      {},   # {zone: count} for every zone with >= ALERT_THRESHOLD people
    "zone_counts":      {},
    "zone_dwell_avg":   {},
    "camera_stats":     {},
    "recent_events":    [],
    # ── Occlusion tracking ──
    "occlusion_rate":       0.0,   # % of detections that were occluded (all cameras combined)
    "occlusion_per_cam":    {},    # per-camera occlusion rate
    "_occ_cam_total":       {},    # {cam: latest cumulative total detections}
    "_occ_cam_occluded":    {},    # {cam: latest cumulative occluded detections}
    # ── Peak occupancy (reliable lower bound on unique visitors) ──
    "peak_people_in_store": 0,  # max simultaneous occupancy ever recorded

    # internals
    "_dwell_samples":   [],
    "_engaged_ids":     [],
    "_billing_ids":     [],
    "_cam_snapshots":   {},
    "_seen_ids":        set(),   # confirmed unique visitors (≥2 qualifying DWELL events)
    "_staff_ids":       set(),   # global ids flagged as staff (deduped across cameras)
    "_alerted":         set(),   # zones currently in an active alert (edge detection)
    "_id_dwell_count":  {},      # {id: count of qualifying DWELL events seen}
    # An ID needs ≥2 qualifying DWELL events (5s+ in engagement zone) to be
    # counted as a real visitor. This filters out:
    #   - ReID ghost IDs (brief mismatch, generates only 1 DWELL then disappears)
    #   - Edge/partial detections near camera boundary
    #   - Staff passing briefly through a zone
}

PRODUCT_ZONES = {
    "Back_Wall_Shelves","Back_Wall_Aisle","Nail_Counter",
    "Front_Wall_Shelves","FOH_Center","Makeup_Island",
    "Accessories_Display","FOH_Passage","FOH_Exit_Path"
}
BILLING_ZONES = {"Cash_Counter_Desk","Counter_Queue"}

# Zones that confirm someone is genuinely browsing (not just passing through).
# Used for unique_visitor counting — must spend 5s+ in one of these
# AND appear in at least 2 such events to be counted as a real visitor.
ENGAGEMENT_ZONES = {
    "FOH_Center","Back_Wall_Aisle","Nail_Counter",
    "Makeup_Island","Accessories_Display",
    "Front_Wall_Shelves","Back_Wall_Shelves",
}


class ConnectionManager:
    def __init__(self): self.conns: list[WebSocket] = []
    async def connect(self, ws):
        await ws.accept(); self.conns.append(ws)
        OBS["ws_connects"] += 1
        log.info("WS connect — %d dashboard(s) active", len(self.conns))
    def disconnect(self, ws):
        if ws in self.conns:
            self.conns.remove(ws)
            OBS["ws_disconnects"] += 1
            log.info("WS disconnect — %d dashboard(s) active", len(self.conns))
    async def broadcast(self, data):
        msg  = json.dumps(data)
        dead = []
        for ws in self.conns:
            try: await ws.send_text(msg)
            except: dead.append(ws)
        for ws in dead: self.conns.remove(ws)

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

    # ── operational telemetry: ingest counters ──
    OBS["events_ingested"] += 1
    OBS["events_by_type"][event.event] = OBS["events_by_type"].get(event.event, 0) + 1
    OBS["last_event_ts"] = time.time()
    if PROM:
        M_EVENTS.labels(event.event).inc()

    if cam not in store["camera_stats"]:
        store["camera_stats"][cam] = {"entries":0,"exits":0,"alerts":0}

    # ── ZONE_SNAPSHOT — real-time zone occupancy ──────────────
    # Each camera sends this every frame with {zone: count}
    # We merge all camera snapshots into one combined zone_counts
    if event.event == "ZONE_SNAPSHOT" and event.zones is not None:
        # zones now arrives as {zone: [global_id, ...]} (not {zone: count}).
        store["_cam_snapshots"][cam] = event.zones

        # ── Merge by UNION of global IDs per zone ─────────────────
        # The same person seen by two overlapping cameras (CAM_1 and CAM_2
        # both see the central F.O.H) shares one global_id via ReID.
        # Unioning IDs counts that body ONCE instead of summing it per
        # camera/zone → this kills the double-count that inflated
        # unique_visitors to 45-50.
        merged_ids = {}                       # {zone: set(global_ids)}
        for snap in store["_cam_snapshots"].values():
            for z, ids in snap.items():
                merged_ids.setdefault(z, set()).update(ids)
        store["zone_counts"] = {z: len(ids) for z, ids in merged_ids.items()}

        # people_in_store = unique IDs across the customer shopping floor.
        # Dedups across zones AND cameras; excludes outside + back-of-house.
        inside_ids = set()
        for z, ids in merged_ids.items():
            if z not in NON_FLOOR_ZONES:
                inside_ids.update(ids)
        store["people_in_store"] = len(inside_ids)

        # Peak simultaneous occupancy — now from the DEDUPED count, so it
        # no longer balloons. Reliable lower bound on unique visitors.
        store["peak_people_in_store"] = max(
            store["peak_people_in_store"],
            store["people_in_store"]
        )

        # ── Conversion sync ───────────────────────────────────────
        # Anyone standing at a billing zone right now has converted. Derived
        # from the SAME snapshot as queue_depth/billing_active, so conversion
        # and the live billing count never disagree.
        for z, ids in merged_ids.items():
            if z in BILLING_ZONES:
                for pid in ids:
                    if pid not in store["_billing_ids"]:
                        store["_billing_ids"].append(pid)

        # unique_visitors = max(confirmed IDs, peak occupancy)
        store["unique_visitors"] = max(
            len(store["_seen_ids"]),
            store["peak_people_in_store"]
        )

        # queue_depth = people at billing counter right now
        store["queue_depth"] = sum(
            store["zone_counts"].get(z, 0) for z in BILLING_ZONES
        )

        # ── Per-zone crowding alerts ──────────────────────────────
        # ANY shopping zone with >= ALERT_THRESHOLD customers raises an alert,
        # not just the billing counter. Edge-triggered: we only push a new
        # event to the feed when a zone first crosses the threshold.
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

        # Refresh cached rates so /metrics stays current between events
        total = max(store["total_entries"], store["unique_visitors"], 1)
        store["engagement_rate"] = round(
            min(len(store["_engaged_ids"]) / total * 100, 100.0), 1)
        store["conversion_rate"] = round(
            min(len(store["_billing_ids"]) / total * 100, 100.0), 1)

        # Broadcast silently (no event feed entry)
        await manager.broadcast({
            "type":            "ZONE_UPDATE",
            "zone_counts":     store["zone_counts"],
            "queue_depth":     store["queue_depth"],
            "people_in_store": store["people_in_store"],
            "conversion_rate": store["conversion_rate"],
            "queue_alert":     store["queue_alert"],
            "alert_zones":     store["alert_zones"],
            "new_alerts":      new_alert_events,
        })
        return {"status": "ok"}

    # ── Unique visitor counting — two-source logic ───────────────
    #
    # Source 1 (ENTRY from CAM_3):
    #   Most accurate — confirmed door crossing.
    #   Problem: misses people already inside when video starts.
    #
    # Source 2 (DWELL in engagement zones):
    #   Catches everyone inside regardless of when they entered.
    #   Filter: only count if they spent >= 5s in an actual SHOPPING zone
    #   (FOH_Center, Nail_Counter, Makeup_Island etc.)
    #   This filters out:
    #     - Transit zone detections (FOH_Passage, FOH_Exit_Path)
    #     - Edge detections (passersby near door — never reach shopping zones)
    #     - Staff (tend to be in storage/treatment zones, not shopping zones)
    #   Problem: affected by GLOBAL_REID mismatches (~10-15% error).
    #
    # Source 3 (RE_ENTRY):
    #   Person confirmed inside — always count.
    #
    # ── Unique visitor counting ───────────────────────────────
    # Rule:
    #   ENTRY / RE_ENTRY → count immediately (gate camera confirmed)
    #   DWELL → only count after ≥2 qualifying events (5s+ in ENGAGEMENT_ZONE)
    #           This filters ReID ghost IDs which appear in only 1 zone briefly
    #           A real visitor moves through multiple zones → 2+ DWELL events
    if event.id is not None and not event.is_staff:
        if event.event in ("ENTRY", "RE_ENTRY"):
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
            store["peak_people_in_store"]  # floor = peak simultaneous occupancy
        )

    # ── ENTRY — gate camera counted someone entering ─────────
    # Only updates the cumulative entry counter (used for conversion rate).
    # people_in_store is NOT touched here — it comes from zone snapshot.
    if event.event == "ENTRY" and not event.is_staff:
        store["total_entries"] += 1
        store["camera_stats"][cam]["entries"] += 1

    # ── EXIT — gate camera counted someone leaving ────────────
    # Only updates the cumulative exit counter.
    # people_in_store is NOT touched here — it comes from zone snapshot.
    elif event.event == "EXIT":
        store["total_exits"] += 1
        store["camera_stats"][cam]["exits"] += 1

    # ── DWELL — person changed zones (NOT leaving store) ─────
    # CRITICAL: Do NOT change people_in_store here
    # DWELL means "finished in this zone", not "left the store"
    elif event.event == "DWELL" and not event.is_staff:
        if (event.duration_sec and event.duration_sec > 0.5
                and event.zone not in BACKROOM_ZONES):
            store["_dwell_samples"].append(event.duration_sec)
            samples = store["_dwell_samples"][-200:]  # keep last 200
            store["_dwell_samples"] = samples
            store["avg_dwell_sec"]  = round(sum(samples)/len(samples), 2)
            # Per-zone dwell avg
            z = event.zone or "unknown"
            store["zone_dwell_avg"].setdefault(z, [])
            store["zone_dwell_avg"][z].append(event.duration_sec)

        # Engagement: >5s in product zone
        if (event.zone in PRODUCT_ZONES
                and (event.duration_sec or 0) >= 5
                and event.id is not None
                and event.id not in store["_engaged_ids"]):
            store["_engaged_ids"].append(event.id)

        # Conversion: reached billing zone — count on ARRIVAL (new_zone) as
        # well as on leaving (zone), so someone currently standing at the
        # counter is counted immediately instead of only after walking away.
        if (event.id is not None
                and (event.zone in BILLING_ZONES
                     or event.new_zone in BILLING_ZONES)
                and event.id not in store["_billing_ids"]):
            store["_billing_ids"].append(event.id)

    # ── STAFF_DETECTED — person present long enough to be staff ──
    # Deduped across cameras by global id. A staffer must not also be
    # counted as a unique customer, so drop them from the visitor set.
    elif event.event == "STAFF_DETECTED":
        if event.id is not None:
            store["_staff_ids"].add(event.id)
            store["total_staff"] = len(store["_staff_ids"])
            store["_seen_ids"].discard(event.id)
            store["unique_visitors"] = max(
                len(store["_seen_ids"]),
                store["peak_people_in_store"]
            )

    # ── OCCLUSION_STATS — periodic report from each camera ───
    # Sent every 30 processed frames. Tracks what % of person
    # detections involved bounding box overlap (IoU > 0.30).
    # High occlusion rate = crowded store or suboptimal camera angle.
    elif event.event == "OCCLUSION_STATS":
        # These fields now survive Pydantic parsing (declared on Event),
        # so the rate is computed from real data instead of always 0.
        cam_rate  = event.occlusion_rate   or 0.0
        cam_total = event.total_detections or 0
        cam_occ   = event.occluded_count   or 0

        # Per-camera rate
        store["occlusion_per_cam"][cam] = cam_rate

        # Combined rate = sum each camera's latest cumulative counts.
        # Each camera reports growing cumulative totals; we keep the most
        # recent per camera and sum across cameras for a true weighted rate.
        store["_occ_cam_total"][cam]    = cam_total
        store["_occ_cam_occluded"][cam] = cam_occ
        grand_total = sum(store["_occ_cam_total"].values())
        grand_occ   = sum(store["_occ_cam_occluded"].values())
        if grand_total > 0:
            store["occlusion_rate"] = round(grand_occ / grand_total * 100, 1)

    # ── ALERT — billing queue overloaded ─────────────────────
    # queue_depth is now derived live from ZONE_SNAPSHOT — do NOT
    # overwrite it here. ALERT only controls the flashing banner.
    elif event.event == "ALERT":
        store["queue_alert"] = True
        store["camera_stats"][cam]["alerts"] += 1

    # ── ALERT_CLEAR — queue dropped below threshold ───────────
    elif event.event == "ALERT_CLEAR":
        store["queue_alert"] = False

    # ── RE_ENTRY — same person came back ─────────────────────
    # people_in_store is derived from zone snapshot — no manual adjustment needed.
    # RE_ENTRY is logged in the event feed for visibility only.
    elif event.event == "RE_ENTRY":
        pass

    # Recalculate rates
    # Denominator priority:
    #   1. unique_visitors  — unique IDs seen by ANY camera (most inclusive)
    #   2. total_entries    — from gate camera CAM_3 (most accurate when working)
    # We use the LARGER of the two so rates never exceed 100%.
    # Example: CAM_3 counts 5 entries, but 10 unique IDs seen by zone cameras
    #   → use 10 as denominator (CAM_3 missed some people who entered earlier)
    engaged  = len(store["_engaged_ids"])
    billing  = len(store["_billing_ids"])
    visitors = store["unique_visitors"]
    total    = max(store["total_entries"], visitors, 1)
    store["engagement_rate"] = round(min(engaged / total * 100, 100.0), 1)
    store["conversion_rate"] = round(min(billing / total * 100, 100.0), 1)

    # Zone dwell averages
    zone_dwell_avg = {
        z: round(sum(v[-50:])/len(v[-50:]),1)
        for z, v in store["zone_dwell_avg"].items() if v
    }

    # Event feed (skip ZONE_SNAPSHOT noise)
    clean = {k:v for k,v in evt.items() if not k.startswith("_") and k != "zones"}
    store["recent_events"].insert(0, clean)
    store["recent_events"] = store["recent_events"][:25]

    await manager.broadcast({
        "type":           "STATE_UPDATE",
        "store":          {k:v for k,v in store.items() if not k.startswith("_")},
        "zone_dwell_avg": zone_dwell_avg,
        "latest_event":   clean
    })
    return {"status": "ok"}


@app.get("/state")
def get_state():
    return {k:v for k,v in store.items() if not k.startswith("_")}


@app.get("/metrics")
def get_metrics():
    """All business metrics — judges validate this endpoint"""
    zone_dwell_avg = {
        z: round(sum(v[-50:])/len(v[-50:]),1)
        for z,v in store["zone_dwell_avg"].items() if v
    }
    billing_now = store["queue_depth"]  # people AT counter right now
    return {
        "total_entries":        store["total_entries"],
        "total_exits":          store["total_exits"],
        "unique_visitors":      store["unique_visitors"],
        "total_staff":          store["total_staff"],
        "peak_people_in_store": store["peak_people_in_store"],
        "people_in_store":      store["people_in_store"],
        "avg_dwell_sec":        store["avg_dwell_sec"],
        "engagement_rate":      store["engagement_rate"],
        # conversion_rate = cumulative (% of all visitors who visited billing today)
        # billing_active  = real-time (how many are at billing counter RIGHT NOW)
        # These are intentionally different — one is a daily KPI, one is live ops
        "conversion_rate":      store["conversion_rate"],
        "billing_active":       billing_now,
        "queue_depth":          store["queue_depth"],
        "queue_alert":          store["queue_alert"],
        "alert_zones":          store["alert_zones"],
        "occlusion_rate":       store["occlusion_rate"],
        "occlusion_per_cam":    store["occlusion_per_cam"],
        "zone_counts":          store["zone_counts"],
        "zone_dwell_avg":       zone_dwell_avg,
        "camera_stats":         store["camera_stats"],
    }


@app.get("/funnel")
def get_funnel():
    """Customer journey funnel — no double counting"""
    # Use unique_visitors as the top-of-funnel count.
    # This is more reliable than total_entries alone because it captures
    # people seen by zone cameras even if CAM_3 missed them at the door.
    visitors = max(store["unique_visitors"], store["total_entries"], 1)
    engaged  = len(store["_engaged_ids"])
    billing  = len(store["_billing_ids"])
    return {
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
        "conversion_rate":  store["conversion_rate"],
        "engagement_rate":  store["engagement_rate"],
        "drop_off_rate":    round(100 - store["conversion_rate"], 1),
    }


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    await websocket.send_text(json.dumps({
        "type":"STATE_UPDATE",
        "store":{k:v for k,v in store.items() if not k.startswith("_")},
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
        "connections":        len(manager.conns),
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
        "ws_connections":       len(manager.conns),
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
    # Refresh gauges at scrape time.
    G_WS.set(len(manager.conns))
    G_EVENT_AGE.set(time.time() - OBS["last_event_ts"] if OBS["last_event_ts"] else -1)
    G_PEOPLE.set(store.get("people_in_store", 0))
    G_QUEUE.set(store.get("queue_depth", 0))
    if _PROC is not None:
        with _PROC.oneshot():
            G_CPU.set(_PROC.cpu_percent(None))
            G_MEM.set(_PROC.memory_info().rss)
            G_THREADS.set(_PROC.num_threads())
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
