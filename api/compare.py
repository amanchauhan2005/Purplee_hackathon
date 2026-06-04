"""
compare.py — per-store KPI comparison computed from events.jsonl.

Every canonical event carries its store (store_id / store_code), so we can run
BOTH stores in parallel (run_all.py with no --store) and compare them. This
reads the live-growing events.jsonl and aggregates KPIs per store, so the
comparison reflects whatever has streamed so far.
"""
import os
import json
from datetime import datetime
from collections import defaultdict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.getenv("EVENTS_LOG", os.path.join(_ROOT, "events.jsonl"))

STORE_NAMES = {"ST1008": "Store 1", "ST1076": "Store 2"}
REVENUE_TYPES = {"SHELF", "DISPLAY"}


def _code_to_id(code):
    if not code:
        return None
    return "ST" + code.split("_")[-1] if code.startswith("store_") else code


def _parse(t):
    try:
        return datetime.fromisoformat(t).timestamp()
    except Exception:
        return None


def _blank():
    return {
        "events": 0, "entries": 0, "staff": 0,
        "_visitors": set(), "_engaged": set(), "_billing": set(),
        "gender": {"M": 0, "F": 0}, "age_buckets": defaultdict(int),
        "queue_completed": 0, "queue_abandoned": 0, "_waits": [],
        "zone_by_type": defaultdict(int), "_open": {}, "_dwells": [],
    }


def compute_comparison(path=None):
    path = path or _PATH
    stores = defaultdict(_blank)
    if not os.path.exists(path):
        return {"stores": {}, "names": STORE_NAMES}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            sid = r.get("store_id") or _code_to_id(r.get("store_code"))
            if not sid:
                continue
            s = stores[sid]
            s["events"] += 1
            et = r.get("event_type")
            if et in ("entry", "exit"):
                if r.get("id_token"):
                    s["_visitors"].add(("t", r["id_token"]))
                if et == "entry":
                    if r.get("is_staff"):
                        s["staff"] += 1
                    else:
                        s["entries"] += 1
                    if r.get("gender_pred") in ("M", "F"):
                        s["gender"][r["gender_pred"]] += 1
                    if r.get("age_bucket"):
                        s["age_buckets"][r["age_bucket"]] += 1
            elif et in ("zone_entered", "zone_exited"):
                tid = r.get("track_id")
                if tid is not None:
                    s["_visitors"].add(("k", tid))
                zt = r.get("zone_type")
                if et == "zone_entered":
                    s["zone_by_type"][zt] += 1
                    if zt in REVENUE_TYPES and tid is not None:
                        s["_engaged"].add(tid)
                    if zt == "BILLING" and tid is not None:
                        s["_billing"].add(tid)
                    if r.get("gender") in ("M", "F"):
                        s["gender"][r["gender"]] += 1
                    if r.get("age_bucket"):
                        s["age_buckets"][r["age_bucket"]] += 1
                key = (tid, r.get("zone_id"))
                t = _parse(r.get("event_time"))
                if et == "zone_entered":
                    s["_open"][key] = t
                elif key in s["_open"] and t and s["_open"][key]:
                    s["_dwells"].append(max(0.0, t - s["_open"].pop(key)))
            elif et and "queue" in et:
                if et == "queue_completed":
                    s["queue_completed"] += 1
                else:
                    s["queue_abandoned"] += 1
                if r.get("wait_seconds") is not None:
                    s["_waits"].append(r["wait_seconds"])

    out = {}
    for sid, s in stores.items():
        uniq = len(s["_visitors"]) or 1
        q = s["queue_completed"] + s["queue_abandoned"]
        g = s["gender"]; gt = g["M"] + g["F"]
        out[sid] = {
            "name": STORE_NAMES.get(sid, sid),
            "events": s["events"],
            "unique_visitors": len(s["_visitors"]),
            "entries": s["entries"],
            "staff": s["staff"],
            "avg_dwell_sec": round(sum(s["_dwells"]) / len(s["_dwells"]), 1) if s["_dwells"] else 0,
            "engagement_rate": round(100 * len(s["_engaged"]) / uniq, 1),
            "conversion_rate": round(100 * len(s["_billing"]) / uniq, 1),
            "pct_female": round(100 * g["F"] / gt, 1) if gt else 0,
            "pct_male": round(100 * g["M"] / gt, 1) if gt else 0,
            "top_age_bucket": max(s["age_buckets"], key=s["age_buckets"].get) if s["age_buckets"] else "—",
            "queue_completed": s["queue_completed"],
            "queue_abandoned": s["queue_abandoned"],
            "abandon_rate": round(100 * s["queue_abandoned"] / q, 1) if q else 0,
            "avg_wait_sec": round(sum(s["_waits"]) / len(s["_waits"]), 1) if s["_waits"] else 0,
            "zone_by_type": dict(s["zone_by_type"]),
        }
    return {"stores": out, "names": STORE_NAMES}
