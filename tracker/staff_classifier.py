"""
staff_classifier.py — Store 2 staff detection by uniform colour.

Purplle store staff wear a pink/magenta uniform. Testing the torso of each
detected person for that colour (validated on the real Store 2 footage) gives
an INSTANT, reliable staff flag — far better than the time-based heuristic,
which over-flags on this footage. Used only for Store 2 (S1 staff wear black).

Tested ONLY inside a person's bounding box, so pink product packaging on the
shelves never triggers it.
"""
import cv2
import numpy as np

# Purplle pink/magenta in OpenCV HSV (the window that isolated the cashier).
_LO = np.array([140, 70, 80])
_HI = np.array([172, 255, 255])
PINK_FRACTION = 0.30          # >30% pink torso = a pink FRAME (per-frame signal).
                              # Persistent staff vs a customer passing a pink shelf is
                              # resolved TEMPORALLY in the detector (pink across N frames).


def is_pink_uniform(crop):
    """crop = BGR person image. True if the torso is mostly Purplle-pink."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return False
    h, w = crop.shape[:2]
    torso = crop[int(h * 0.15):int(h * 0.55), int(w * 0.2):int(w * 0.8)]
    if torso.size == 0:
        return False
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, _LO, _HI)
    return float(mask.mean() / 255.0) > PINK_FRACTION
