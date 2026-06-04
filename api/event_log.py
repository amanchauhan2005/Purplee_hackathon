"""
event_log.py — write the MANDATORY submission deliverable: events.jsonl in the
exact sample_events.jsonl schema.

The pipeline emits internal events (ENTRY/EXIT/DWELL/...). This module
translates each into the canonical schema and appends one JSON object per line
to events.jsonl (project root). Three event families, matching the sample:

  entry / exit          -> id_token, store_code, gender_pred/age_pred/age_bucket,
                           is_face_hidden, group_id/group_size, is_staff
  zone_entered/_exited  -> track_id, store_id, zone_id/zone_name/zone_type,
                           is_revenue_zone, zone_hotspot_x/y, gender/age/age_bucket
  queue_completed/_abandoned -> queue_event_id, queue_join/served/exit_ts,
                           wait_seconds, queue_position_at_join, abandoned, ...

Staff are excluded from the zone/queue streams (graded "staff exclusion").

PERFORMANCE: The file handle is opened once and kept open (no open/close per
event). Writes are buffered and flushed every FLUSH_INTERVAL events to keep disk
I/O off the hot path. On reset() the handle is closed and reopened.
"""
import os
import json
import uuid
import threading
from datetime import datetime
import atexit

_LOCK = threading.Lock()
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.getenv("EVENTS_LOG", os.path.join(_ROOT, "events.jsonl"))
_FH = None                # persistent file handle (opened once in reset())
_FLUSH_COUNTER = 0
FLUSH_INTERVAL = 10       # flush to disk every N writes (not every single one)

# zone_name -> (zone_type, is_revenue_zone)   — drives zone_type + is_revenue_zone
ZONE_META = {
    "Back_Wall_Shelves":   ("SHELF", "Yes"),
    "Front_Wall_Shelves":  ("SHELF", "Yes"),
    "Back_Wall_Aisle":     ("AISLE", "No"),
    "Nail_Counter":        ("SHELF", "Yes"),
    "Makeup_Island":       ("DISPLAY", "Yes"),
    "Accessories_Display": ("DISPLAY", "Yes"),
    "FOH_Center":          ("FLOOR", "No"),
    "FOH_Passage":         ("AISLE", "No"),
    "Cash_Counter_Desk":   ("BILLING", "Yes"),
    "Counter_Queue":       ("BILLING", "Yes"),
    "Entrance_Threshold":  ("ENTRY", "No"),
    "Outside":             ("OUTSIDE", "No"),
}
BILLING_ZONES = {"Cash_Counter_Desk", "Counter_Queue"}
QUEUE_ABANDON_SEC = 45    # waited longer than this with no checkout -> abandoned


def _store_ids(camera_id):
    """Derive (store_code, store_id) from the camera key prefix (S1_/S2_)."""
    s = (camera_id or "")[:2]
    if s == "S1":
        return "store_1008", "ST1008"
    if s == "S2":
        return "store_1076", "ST1076"
    return "store_0000", "ST0000"


def _iso(ts):
    try:
        return datetime.fromtimestamp(float(ts)).isoformat()
    except Exception:
        return datetime.now().isoformat()


def _close():
    global _FH
    if _FH is not None:
        _FH.flush()
        _FH.close()
        _FH = None


def _write(obj):
    global _FLUSH_COUNTER
    line = json.dumps(obj) + "\n"
    with _LOCK:
        fh = _FH
        if fh is None:
            return
        fh.write(line)
        _FLUSH_COUNTER += 1
        if _FLUSH_COUNTER >= FLUSH_INTERVAL:
            fh.flush()
            _FLUSH_COUNTER = 0


def reset():
    """Truncate events.jsonl — called once at API startup for a clean run."""
    _close()
    with _LOCK:
        os.makedirs(os.path.dirname(_PATH), exist_ok=True)
        global _FH, _FLUSH_COUNTER
        _FH = open(_PATH, "w", encoding="utf-8")
        _FLUSH_COUNTER = 0


def path():
    return _PATH


# Ensure the file handle is closed on interpreter exit.
atexit.register(_close)


def _zone(store_id, cam, pid, etype, zone_name, ts, hx, hy, g, a, ab):
    ztype, rev = ZONE_META.get(zone_name, ("ZONE", "No"))
    _write({
        "event_type": etype,
        "track_id": pid,
        "store_id": store_id,
        "camera_id": cam,
        "zone_id": f"{store_id}_{cam}_{zone_name}",
        "zone_name": zone_name,
        "zone_type": ztype,
        "is_revenue_zone": rev,
        "event_time": _iso(ts),
        "zone_hotspot_x": round(float(hx), 1),
        "zone_hotspot_y": round(float(hy), 1),
        "gender": g, "age": a, "age_bucket": ab,
    })


def _queue(store_id, cam, pid, zone_name, ts, wait, hx, hy, g, a, ab, position=None):
    ztype, rev = ZONE_META.get(zone_name, ("BILLING", "Yes"))
    wait = float(wait or 0)
    join = (float(ts) - wait) if ts else None
    # No POS "served" signal, so infer from wait time: a LONG wait with no
    # checkout means the shopper gave up (abandoned); shorter waits = served /
    # completed. Matches the sample (completed waits 8s/13s; abandoned wait 65s).
    abandoned = wait > QUEUE_ABANDON_SEC
    _write({
        "queue_event_id": str(uuid.uuid4()),
        "event_type": "queue_abandoned" if abandoned else "queue_completed",
        "track_id": pid,
        "store_id": store_id,
        "camera_id": cam,
        "zone_id": f"{store_id}_{cam}_{zone_name}",
        "zone_name": zone_name,
        "zone_type": ztype,
        "is_revenue_zone": rev,
        "queue_join_ts": _iso(join) if join else None,
        "queue_served_ts": None if abandoned else _iso(ts),
        "queue_exit_ts": _iso(ts),
        "wait_seconds": int(round(wait)),
        "queue_position_at_join": position,
        "abandoned": bool(abandoned),
        "zone_hotspot_x": round(float(hx), 1),
        "zone_hotspot_y": round(float(hy), 1),
        "gender": g, "age": a, "age_bucket": ab,
    })


def log_internal_event(evt: dict):
    """Translate ONE internal pipeline event into canonical schema line(s)."""
    etype = evt.get("event")
    cam = evt.get("camera_id") or "UNKNOWN"
    ts = evt.get("timestamp")
    pid = evt.get("id")
    if pid is None and etype in ("ENTRY", "EXIT", "DWELL"):
        return
    store_code, store_id = _store_ids(cam)
    g, a, ab = evt.get("gender"), evt.get("age"), evt.get("age_bucket")

    if etype in ("ENTRY", "EXIT"):
        _write({
            "event_type": "entry" if etype == "ENTRY" else "exit",
            "id_token": f"ID_{pid}",
            "store_code": store_code,
            "camera_id": cam,
            "event_timestamp": _iso(ts),
            "is_staff": bool(evt.get("is_staff", False)),
            "gender_pred": g, "age_pred": a, "age_bucket": ab,
            "is_face_hidden": evt.get("is_face_hidden", True),
            "group_id": evt.get("group_id"),
            "group_size": evt.get("group_size"),
        })

    elif etype == "DWELL":
        if evt.get("is_staff"):                 # staff excluded from zone/queue stream
            return
        hx, hy = evt.get("feet_x", 0), evt.get("feet_y", 0)
        left, entered = evt.get("zone"), evt.get("new_zone")
        if left:
            _zone(store_id, cam, pid, "zone_exited", left, ts, hx, hy, g, a, ab)
            if left in BILLING_ZONES:
                _queue(store_id, cam, pid, left, ts, evt.get("duration_sec", 0), hx, hy, g, a, ab,
                       evt.get("queue_position_at_join"))
        if entered:
            _zone(store_id, cam, pid, "zone_entered", entered, ts, hx, hy, g, a, ab)
