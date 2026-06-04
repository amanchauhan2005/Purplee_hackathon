import time
from zone_config import BOTTLENECK_LIMIT
from reid import GLOBAL_REID

STAFF_THRESHOLD_SEC  = 90   # seconds. Clips are ~2 min, so 90s = present for
                            # ~65% of the video => staff, not a passing shopper.
                            # Tune up (120) if customers slip through, down (60)
                            # if real staff aren't being caught.
REENTRY_BUFFER_SEC   = 30
REENTRY_DISTANCE_PX  = 80

PRODUCT_ZONES = {
    "Back_Wall_Shelves","Back_Wall_Aisle","Nail_Counter",
    "Front_Wall_Shelves","FOH_Center","Makeup_Island",
    "Accessories_Display","FOH_Passage","FOH_Exit_Path"
}
BILLING_ZONES    = {"Cash_Counter_Desk","Counter_Queue"}
OUTSIDE_ZONES    = {"Outside", "Entrance_Threshold"}
# NOTE: None (gap between polygons) is intentionally NOT here.
# A person stepping off a zone polygon is NOT outside the store —
# they're just in an uncovered floor area. Treating None as "outside"
# caused phantom EXITs every time someone walked between zones.

# ENGAGEMENT_ZONES is a strict subset of PRODUCT_ZONES.
# Only these zones count as "actively browsing products".
# Passageways (FOH_Passage, FOH_Exit_Path) and service areas
# (PMU_Treatment_Area) are excluded — walking through doesn't
# mean the customer is engaged with products.
ENGAGEMENT_ZONES = {
    "FOH_Center",           # main floor — actively looking at products
    "Back_Wall_Aisle",      # back aisle browsing
    "Nail_Counter",         # nail products section
    "Makeup_Island",        # makeup section
    "Accessories_Display",  # accessories
    "Front_Wall_Shelves",   # front wall product shelves
    "Back_Wall_Shelves",    # back wall product shelves
}

ENGAGEMENT_MIN_S = 5.0


class StateMachine:
    def __init__(self, camera_id="CAM_1"):
        self.camera_id      = camera_id
        self.active_people  = {}
        self.recently_left  = {}
        self.events         = []
        self.total_entries  = 0
        self.total_exits    = 0
        self.staff_count    = 0
        self.engaged_ids    = set()
        self.billing_ids    = set()
        self.zone_dwells    = {}   # {zone: [sec, ...]}
        self._last_billing  = 0    # for alert reset detection

    # ── Re-entry guard ────────────────────────────────────────
    def _find_reentry(self, fx, fy):
        now = time.time()
        best, best_d = None, float("inf")
        for oid, d in list(self.recently_left.items()):
            if now - d["left_time"] > REENTRY_BUFFER_SEC:
                del self.recently_left[oid]; continue
            dist = ((fx-d["last_feet"][0])**2 + (fy-d["last_feet"][1])**2)**.5
            if dist < REENTRY_DISTANCE_PX and dist < best_d:
                best_d, best = dist, oid
        return best

    # ── Entry line crossing (horizontal or vertical) ──────────
    def _check_crossing(self, pid, fx, fy, cfg):
        prev = self.active_people[pid].get("last_feet")
        if not prev: return None
        px, py = prev
        d  = cfg.get("entry_direction","none")
        lx = cfg.get("entry_line_x",0)
        ly = cfg.get("entry_line_y",0)
        if d == "right_to_left" and lx:
            if px > lx and fx <= lx: return "ENTRY"
            if px <= lx and fx > lx: return "EXIT"
        elif d == "left_to_right" and lx:
            if px < lx and fx >= lx: return "ENTRY"
            if px >= lx and fx < lx: return "EXIT"
        elif d == "top_to_bottom" and ly:
            if py < ly and fy >= ly: return "ENTRY"
            if py >= ly and fy < ly: return "EXIT"
        return None

    # ── Zone-based entry for non-gate cameras ─────────────────
    def _zone_transition(self, prev_zone, new_zone):
        if prev_zone in OUTSIDE_ZONES and new_zone not in OUTSIDE_ZONES:
            return "ENTRY"
        if prev_zone not in OUTSIDE_ZONES and new_zone in OUTSIDE_ZONES:
            return "EXIT"
        return None

    # ── Staff check ───────────────────────────────────────────
    def _check_staff(self, pid):
        p = self.active_people[pid]
        if p["is_staff"]: return None
        if time.time() - p["store_entry"] >= STAFF_THRESHOLD_SEC:
            p["is_staff"] = True
            self.staff_count += 1
            GLOBAL_REID.mark_as_staff(pid)   # share staff status across cameras
            return {"event":"STAFF_DETECTED","id":pid,
                    "camera_id":self.camera_id,"timestamp":time.time()}
        return None

    # ── External staff flag (e.g. Store 2 pink-uniform detection) ──
    def mark_staff(self, pid):
        p = self.active_people.get(pid)
        if p is not None and not p["is_staff"]:
            p["is_staff"] = True
            self.staff_count += 1
            GLOBAL_REID.mark_as_staff(pid)

    # ── MAIN UPDATE ───────────────────────────────────────────
    def update(self, detected_ids: dict, cam_config: dict = None):
        if cam_config is None: cam_config = {}
        has_line     = (cam_config.get("entry_direction","none") != "none" and
                        (cam_config.get("entry_line_x",0) or cam_config.get("entry_line_y",0)))
        fired        = []
        now          = time.time()
        current_zone_map = {}  # {pid: zone} — for snapshot

        # ── People detected this frame ────────────────────────
        for pid, info in detected_ids.items():
            zone = info.get("zone")
            fx   = info.get("feet_x", 0)
            fy   = info.get("feet_y", 0)

            if pid not in self.active_people:
                old = self._find_reentry(fx, fy)
                if old:
                    d = self.recently_left.pop(old)
                    self.active_people[pid] = {
                        "zone":zone,"zone_entry":now,"store_entry":now,  # fresh clock on re-entry → churned ids no longer inherit old time and over-flag as staff
                        "last_feet":(fx,fy),"is_staff":d.get("is_staff",False),
                        "crossed": zone not in OUTSIDE_ZONES,  # inside only if truly inside
                        "real_customer":True,"prev_zone":d.get("last_zone")
                    }
                    GLOBAL_REID.reset_exit_claim(pid)   # can exit again after re-entry
                    fired.append({"event":"RE_ENTRY","id":pid,"old_id":old,
                                  "zone":zone,"camera_id":self.camera_id,"timestamp":now})
                else:
                    # Zone cameras (CAM_1/2/4/5): mark real_customer for analytics
                    # but NEVER fire ENTRY — only the gate camera (CAM_3) counts entries.
                    # Reason: zone cameras are interior cameras. They can't reliably tell
                    # when someone first entered vs was already inside. Only the door
                    # camera (CAM_3) has that information via line crossing.
                    is_real = not has_line and zone not in OUTSIDE_ZONES and zone is not None
                    self.active_people[pid] = {
                        "zone":zone,"zone_entry":now,"store_entry":now,
                        "last_feet":(fx,fy),"is_staff":False,
                        "crossed": not has_line,"real_customer":is_real,"prev_zone":None
                    }
                    # No ENTRY event fired — just tracking for dwell/engagement analytics
            else:
                p         = self.active_people[pid]
                prev_zone = p["zone"]

                # ── Gate entry/exit via VERIFIED zone polygons ──
                # CAM_3 is the only camera with Outside/Threshold zones,
                # so only it runs this. Outside/Threshold -> Inside = ENTRY,
                # Inside -> Outside/Threshold = EXIT. Robust to feet jumps
                # and partial detections (vs the old pixel line). The
                # per-person "crossed" flag means "currently inside per gate",
                # so the same person can legitimately enter/exit repeatedly.
                if has_line:
                    ztrans = self._zone_transition(prev_zone, zone)
                    if ztrans == "ENTRY" and not p["crossed"]:
                        p["crossed"] = True
                        p["real_customer"] = True
                        self.total_entries += 1
                        fired.append({"event":"ENTRY","id":pid,"zone":zone,
                                      "camera_id":self.camera_id,"is_staff":False,
                                      "feet_x":fx,"feet_y":fy,"timestamp":now})
                    elif ztrans == "EXIT" and p["crossed"]:
                        p["crossed"] = False
                        self.total_exits += 1
                        fired.append({"event":"EXIT","id":pid,"zone":zone,
                                      "camera_id":self.camera_id,
                                      "feet_x":fx,"feet_y":fy,"timestamp":now})
                else:
                    # Zone cameras: update real_customer flag only — NO ENTRY/EXIT events.
                    # ENTRY/EXIT counting is exclusively the gate camera's job (CAM_3).
                    # Zone cameras only contribute dwell time, zone occupancy, and analytics.
                    if prev_zone != zone:
                        # If they move INTO an inside zone, mark as real customer for analytics
                        if zone not in OUTSIDE_ZONES and zone is not None:
                            p["real_customer"] = True
                        # If they move INTO an outside zone, unmark — stops DWELL spam for outside
                        elif zone in OUTSIDE_ZONES:
                            p["real_customer"] = False
                        # real_customer stays unchanged when moving to None (gap between polygons)

                # ── Zone change → DWELL ─────────────────────────
                # IMPORTANT: DWELL = person left a zone (zone change)
                # DWELL does NOT mean person left the store
                # people_in_store is only changed by ENTRY/EXIT
                if zone != prev_zone and prev_zone is not None:
                    dwell = now - p["zone_entry"]

                    # Only count as engaged if they spent time in an active shopping zone
                    if prev_zone in ENGAGEMENT_ZONES and dwell >= ENGAGEMENT_MIN_S:
                        self.engaged_ids.add(pid)
                    if prev_zone in BILLING_ZONES:
                        self.billing_ids.add(pid)

                    self.zone_dwells.setdefault(prev_zone,[]).append(dwell)

                    if p["real_customer"] and not p["is_staff"] and prev_zone:
                        fired.append({
                            "event":"DWELL","id":pid,
                            "zone":prev_zone,             # zone they JUST LEFT
                            "new_zone": zone,             # zone they MOVED TO
                            "duration_sec":round(dwell,2),
                            "camera_id":self.camera_id,
                            "is_staff":p["is_staff"],
                            "feet_x":fx,"feet_y":fy,
                            "timestamp":now
                        })

                    p["zone"]       = zone
                    p["zone_entry"] = now
                    p["prev_zone"]  = prev_zone

                p["last_feet"] = (fx, fy)
                s = self._check_staff(pid)
                if s: fired.append(s)

            current_zone_map[pid] = zone

        # ── People who left the frame ─────────────────────────
        for pid in set(self.active_people) - set(detected_ids):
            p     = self.active_people[pid]
            dwell = now - p["zone_entry"]

            if p["zone"] in BILLING_ZONES: self.billing_ids.add(pid)
            if p["zone"] in ENGAGEMENT_ZONES and dwell >= ENGAGEMENT_MIN_S:
                self.engaged_ids.add(pid)
            self.zone_dwells.setdefault(p["zone"] or "unknown",[]).append(dwell)

            if p["real_customer"] and not p["is_staff"] and p["zone"]:
                fired.append({"event":"DWELL","id":pid,
                              "zone":p["zone"],"new_zone":None,
                              "duration_sec":round(dwell,2),
                              "camera_id":self.camera_id,"is_staff":p["is_staff"],
                              "feet_x":p["last_feet"][0],"feet_y":p["last_feet"][1],
                              "timestamp":now})

            # We do NOT fire EXIT just because a person left the gate frame —
            # that's ambiguous (they may have walked deeper INTO the store).
            # Real exits are caught above as an Inside -> Outside zone
            # transition. This removes the phantom-EXIT bug that produced
            # exits with no matching entries.

            self.recently_left[pid] = {
                "left_time":now,"last_feet":p["last_feet"],
                "store_entry":p["store_entry"],
                "is_staff":p["is_staff"],"last_zone":p["zone"]
            }
            del self.active_people[pid]

        # ── Bottleneck check with RESET ───────────────────────
        billing_now = sum(1 for p in self.active_people.values()
                          if p["zone"] in BILLING_ZONES and not p["is_staff"])
        limit = cam_config.get("bottleneck_limit", BOTTLENECK_LIMIT)

        if billing_now >= limit:
            fired.append({"event":"ALERT","zone":"Cash_Counter",
                          "queue_depth":billing_now,"limit":limit,
                          "camera_id":self.camera_id,"timestamp":now})
        elif billing_now < limit and self._last_billing >= limit:
            # Queue just dropped below limit → fire ALERT_CLEAR
            fired.append({"event":"ALERT_CLEAR","zone":"Cash_Counter",
                          "queue_depth":billing_now,
                          "camera_id":self.camera_id,"timestamp":now})
        self._last_billing = billing_now

        # ── Zone snapshot (current occupancy per zone) ─────────
        # Send the actual global IDs per zone (not just a count) so the API
        # can dedup a person seen by two overlapping cameras → counted once.
        zone_snapshot = {}   # {zone: [global_id, ...]}
        for pid, p in self.active_people.items():
            if p["zone"] and p["real_customer"] and not p["is_staff"]:
                zone_snapshot.setdefault(p["zone"], []).append(pid)

        fired.append({"event":"ZONE_SNAPSHOT","camera_id":self.camera_id,
                      "zones":zone_snapshot,"timestamp":now})

        return fired

    # ── Metric helpers ────────────────────────────────────────
    def customer_count(self):
        return sum(1 for p in self.active_people.values()
                   if p["real_customer"] and not p["is_staff"])

    def average_dwell_time(self):
        all_d = [d for v in self.zone_dwells.values() for d in v]
        return round(sum(all_d)/len(all_d),2) if all_d else 0.0

    def engagement_rate(self):
        if not self.total_entries: return 0.0
        return round(len(self.engaged_ids)/self.total_entries*100,1)

    def conversion_rate(self):
        if not self.total_entries: return 0.0
        return round(len(self.billing_ids)/self.total_entries*100,1)
