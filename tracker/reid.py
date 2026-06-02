import cv2
import numpy as np
import time
import threading

# ============================================================
# CROSS-CAMERA RE-IDENTIFICATION (ReID)
#
# PROBLEM:
#   ByteTrack assigns IDs per-camera independently.
#   Person in CAM_1 gets ID=42, same person in CAM_2 gets ID=7.
#   Without ReID, the system counts them as 2 different people.
#
# SOLUTION — Two-Pass Matching:
#
#   PASS 1 — Spatial-Temporal Handoff (physics-based):
#     If someone disappeared from camera A recently (0.5–8 seconds ago)
#     and a new person appears in camera B with any reasonable appearance
#     similarity (>0.50), they are almost certainly the same person.
#     Physics reason: a person cannot teleport. If they vanished from
#     CAM_1 and appear in CAM_2 within 8 seconds, it's them.
#     This handles black-shirt / identical-clothing scenarios perfectly
#     because timing compensates for appearance ambiguity.
#
#   PASS 2 — Strict Appearance Matching (colour-based):
#     For cases with no temporal context (person not recently seen),
#     use a stricter threshold (0.82) to avoid false merges.
#     This is the traditional HSV histogram approach.
#
# SIGNATURE = 3 features combined:
#   1. HSV colour histogram (1024 numbers) — what colour are their clothes
#   2. Body aspect ratio   (1 number)     — tall/thin vs short/wide
#   3. Body height ratio   (1 number)     — how large they appear in frame
#   Features 2 and 3 are lightly weighted (tiebreakers when colours match)
#
# WHY HSV NOT BGR:
#   BGR changes with lighting. HSV separates colour (Hue) from brightness
#   (Value). Same shirt under bright vs dim light → same Hue, different Value.
#   We use only Hue + Saturation channels → lighting-invariant.
#
# WHY ASPECT RATIO HELPS WITH BLACK SHIRTS:
#   Everyone in black → all HSV histograms look similar.
#   But a tall thin person (ratio 3.0) vs short wide person (ratio 1.8)
#   gives a small but meaningful score difference — enough to break ties.
# ============================================================

# ── Thresholds ────────────────────────────────────────────────
HANDOFF_THRESHOLD   = 0.50   # appearance similarity for temporal handoff
                              # Lower because timing already confirms it's them
APPEARANCE_THRESHOLD = 0.82  # appearance similarity for non-temporal matching
                              # Strict to avoid merging different people

HANDOFF_WINDOW_MIN  = 0.5    # seconds — minimum gap (person must have left)
HANDOFF_WINDOW_MAX  = 8.0    # seconds — maximum gap (physically possible walk)

SIGNATURE_TTL       = 600    # 10 min — keep signatures for re-entry detection
BODY_FEATURE_WEIGHT = 0.25   # weight for aspect ratio + height features


class GlobalReIDRegistry:
    def __init__(self):
        self._lock           = threading.RLock()
        self._registry       = {}    # { global_id: { signature, last_seen, camera_id, ... } }
        self._local_map      = {}    # { (camera_id, local_id): global_id }
        self._next_gid       = 1
        self._entry_counted  = set() # global_ids that already fired ENTRY
        self._exit_counted   = set() # global_ids that already fired EXIT

    # ──────────────────────────────────────────────────────────
    # SIGNATURE EXTRACTION
    # Builds a feature vector describing this person's appearance
    # ──────────────────────────────────────────────────────────
    def _extract_signature(self, frame, x1, y1, x2, y2):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        h_box = y2 - y1
        w_box = x2 - x1

        # ── Feature 1: HSV colour histogram (torso only) ──────
        # Focus on torso (middle 60%) — most distinctive clothing region
        torso = crop[int(h_box * 0.2): int(h_box * 0.8), :]
        if torso.size == 0:
            return None

        hsv  = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1], None,
            [32, 32],
            [0, 180, 0, 256]
        )
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        hist_flat = hist.flatten()  # 1024 numbers

        # ── Feature 2: Body aspect ratio ─────────────────────
        # Tall thin person vs short wide person
        # Normalized: typical ratio is 1.5 – 4.5, map to 0-1
        aspect = float(h_box) / float(w_box) if w_box > 0 else 2.0
        aspect_norm = float(np.clip((aspect - 1.5) / 3.0, 0.0, 1.0))

        # ── Feature 3: Body height relative to frame ─────────
        # Person far from camera is small, person close is large
        frame_h = frame.shape[0]
        height_norm = float(np.clip(h_box / frame_h, 0.0, 1.0))

        # ── Combine: body features weighted lightly ───────────
        # Scale by BODY_FEATURE_WEIGHT so they influence score
        # but don't dominate the 1024-bin histogram
        body = np.array([aspect_norm, height_norm]) * BODY_FEATURE_WEIGHT

        return np.concatenate([hist_flat, body])  # 1026 numbers total

    # ──────────────────────────────────────────────────────────
    # COSINE SIMILARITY — 1.0 = identical, 0.0 = different
    # ──────────────────────────────────────────────────────────
    def _similarity(self, sig_a, sig_b):
        if sig_a is None or sig_b is None:
            return 0.0
        # Handle mismatched lengths (old vs new signature format)
        min_len = min(len(sig_a), len(sig_b))
        sig_a, sig_b = sig_a[:min_len], sig_b[:min_len]

        dot    = np.dot(sig_a, sig_b)
        norm_a = np.linalg.norm(sig_a)
        norm_b = np.linalg.norm(sig_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    # ──────────────────────────────────────────────────────────
    # PASS 1 — SPATIAL-TEMPORAL HANDOFF
    #
    # Check if someone recently disappeared from another camera.
    # If yes, this new detection is almost certainly that same person
    # (they walked from one camera's view into another).
    # Uses a LOWER appearance threshold because timing compensates.
    # ──────────────────────────────────────────────────────────
    def _find_handoff(self, camera_id, signature, now):
        best_gid   = None
        best_score = 0.0

        for gid, data in self._registry.items():
            # Skip entries from the same camera
            if data["camera_id"] == camera_id:
                continue

            # Check temporal window
            time_since = now - data["last_seen"]
            if not (HANDOFF_WINDOW_MIN <= time_since <= HANDOFF_WINDOW_MAX):
                continue
            # time_since >= 0.5s  → person has actually left previous camera
            # time_since <= 8.0s  → physically possible to walk to this camera

            # Check appearance with low threshold
            score = self._similarity(signature, data["signature"])
            if score > HANDOFF_THRESHOLD and score > best_score:
                best_score = score
                best_gid   = gid

        return best_gid

    # ──────────────────────────────────────────────────────────
    # PASS 2 — STRICT APPEARANCE MATCH
    #
    # No temporal context available. Use strict threshold to avoid
    # merging two different people who happen to look similar.
    # ──────────────────────────────────────────────────────────
    def _find_appearance_match(self, camera_id, signature):
        best_gid   = None
        best_score = 0.0

        for gid, data in self._registry.items():
            if data["camera_id"] == camera_id:
                continue
            score = self._similarity(signature, data["signature"])
            if score > APPEARANCE_THRESHOLD and score > best_score:
                best_score = score
                best_gid   = gid

        return best_gid

    # ──────────────────────────────────────────────────────────
    # MAIN METHOD — called every frame per detected person
    # Returns: (global_id, is_new)
    # ──────────────────────────────────────────────────────────
    def get_global_id(self, camera_id, local_id, frame, x1, y1, x2, y2):
        # Extract signature OUTSIDE the lock (CPU-heavy, safe to parallelize)
        signature = self._extract_signature(frame, x1, y1, x2, y2)

        with self._lock:
            self._cleanup()

            local_key = (camera_id, local_id)

            # ── Already known: same camera, same local_id ─────
            if local_key in self._local_map:
                gid = self._local_map[local_key]
                if gid in self._registry:
                    self._registry[gid]["last_seen"]  = time.time()
                    self._registry[gid]["camera_id"]  = camera_id

                    # Refresh signature every 30 frames.
                    # Frame 1 may be a partial/edge crop — frame 30 is
                    # usually a clean, full-body view → better histogram.
                    count = self._registry[gid].get("frame_count", 0) + 1
                    self._registry[gid]["frame_count"] = count
                    if count % 30 == 0 and signature is not None:
                        self._registry[gid]["signature"] = signature

                return gid, False

            now = time.time()

            # ── PASS 1: Spatial-temporal handoff ──────────────
            # Someone recently disappeared from another camera.
            # Physics says this is the same person — use low threshold.
            matched_gid = self._find_handoff(camera_id, signature, now)

            # ── PASS 2: Strict appearance match ───────────────
            # No recent disappearance — use strict threshold.
            if matched_gid is None:
                matched_gid = self._find_appearance_match(camera_id, signature)

            if matched_gid is not None:
                # Update registry with new camera
                self._registry[matched_gid]["camera_id"]  = camera_id
                self._registry[matched_gid]["local_id"]   = local_id
                self._registry[matched_gid]["last_seen"]  = now
                self._local_map[local_key]                = matched_gid
                return matched_gid, False

            # ── No match — genuinely new person ───────────────
            new_gid = self._next_gid
            self._next_gid += 1
            self._registry[new_gid] = {
                "signature":   signature,
                "last_seen":   now,
                "camera_id":   camera_id,
                "local_id":    local_id,
                "is_staff":    False,
                "frame_count": 0,
            }
            self._local_map[local_key] = new_gid
            return new_gid, True

    # ──────────────────────────────────────────────────────────
    # Staff management
    # ──────────────────────────────────────────────────────────
    def mark_as_staff(self, global_id):
        with self._lock:
            if global_id in self._registry:
                self._registry[global_id]["is_staff"] = True

    def is_staff(self, global_id):
        with self._lock:
            return self._registry.get(global_id, {}).get("is_staff", False)

    # ──────────────────────────────────────────────────────────
    # Cross-camera ENTRY / EXIT deduplication
    # Only the FIRST camera to reach each event fires it.
    # ──────────────────────────────────────────────────────────
    def claim_entry(self, global_id) -> bool:
        with self._lock:
            if global_id in self._entry_counted:
                return False
            self._entry_counted.add(global_id)
            return True

    def claim_exit(self, global_id) -> bool:
        with self._lock:
            if global_id in self._exit_counted:
                return False
            self._exit_counted.add(global_id)
            return True

    def reset_exit_claim(self, global_id):
        """Called on RE_ENTRY so person can exit again later."""
        with self._lock:
            self._exit_counted.discard(global_id)

    # ──────────────────────────────────────────────────────────
    # Memory management — remove expired entries
    # ──────────────────────────────────────────────────────────
    def _cleanup(self):
        now     = time.time()
        expired = [
            gid for gid, d in self._registry.items()
            if now - d["last_seen"] > SIGNATURE_TTL
        ]
        for gid in expired:
            del self._registry[gid]
            self._entry_counted.discard(gid)
            self._exit_counted.discard(gid)

        dead_keys = [
            k for k, gid in self._local_map.items()
            if gid not in self._registry
        ]
        for k in dead_keys:
            del self._local_map[k]

    def total_unique_people(self):
        with self._lock:
            return self._next_gid - 1

    def currently_visible(self):
        with self._lock:
            return len(self._registry)


# ============================================================
# SINGLETON — shared across all 5 camera threads
# ============================================================
GLOBAL_REID = GlobalReIDRegistry()
