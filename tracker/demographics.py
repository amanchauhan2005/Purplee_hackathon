"""
demographics.py — per-person gender + age estimation to fill the canonical
schema's gender_pred / age_pred / age_bucket fields (and is_face_hidden).

Uses OpenCV-DNN with the classic Caffe age/gender nets + a TF face detector,
loaded from tracker/models/. If the model files are absent it degrades
gracefully (returns nulls) so the pipeline still runs.

Predicted age bucket midpoint -> age_pred (int); mapped to schema buckets
("0-17","18-24","25-34","35-44","45-54","55+") -> age_bucket.
"""
import os
import threading
import cv2
import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_FACE_PB  = os.path.join(_DIR, "opencv_face_detector_uint8.pb")
_FACE_PBT = os.path.join(_DIR, "opencv_face_detector.pbtxt")
_AGE_PROTO = os.path.join(_DIR, "age_deploy.prototxt")
_AGE_MODEL = os.path.join(_DIR, "age_net.caffemodel")
_GEN_PROTO = os.path.join(_DIR, "gender_deploy.prototxt")
_GEN_MODEL = os.path.join(_DIR, "gender_net.caffemodel")

_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
_AGE_RANGES = [(0, 2), (4, 6), (8, 12), (15, 20), (25, 32), (38, 43), (48, 53), (60, 100)]
_GENDERS = ["M", "F"]          # Caffe model output order is Male, Female


def _schema_bucket(age):
    if age < 18:  return "0-17"
    if age < 25:  return "18-24"
    if age < 35:  return "25-34"
    if age < 45:  return "35-44"
    if age < 55:  return "45-54"
    return "55+"


class Demographics:
    def __init__(self):
        self.lock = threading.Lock()   # cv2.dnn forward() is not thread-safe
        self.ok = all(os.path.exists(p) for p in
                      [_FACE_PB, _FACE_PBT, _AGE_PROTO, _AGE_MODEL, _GEN_PROTO, _GEN_MODEL])
        if not self.ok:
            print("[DEMO] model files missing — demographics disabled (fields=null)")
            return
        try:
            self.face = cv2.dnn.readNet(_FACE_PB, _FACE_PBT)
            self.age  = cv2.dnn.readNet(_AGE_MODEL, _AGE_PROTO)
            self.gen  = cv2.dnn.readNet(_GEN_MODEL, _GEN_PROTO)
            print("[DEMO] age/gender + face models loaded")
        except Exception as e:
            print("[DEMO] failed to load models:", e)
            self.ok = False

    def predict(self, crop):
        """crop = BGR person image. -> (gender, age, age_bucket, is_face_hidden)."""
        if not self.ok or crop is None or getattr(crop, "size", 0) == 0:
            return None, None, None, True
        h = crop.shape[0]
        head = crop[0:max(1, int(h * 0.75)), :]         # head is in the upper body
        try:
            blob = cv2.dnn.blobFromImage(head, 1.0, (300, 300), [104, 117, 123], True, False)
            with self.lock:
                self.face.setInput(blob)
                det = self.face.forward()
        except Exception:
            return None, None, None, True
        best, bestc = None, 0.0
        hh, hw = head.shape[:2]
        for i in range(det.shape[2]):
            c = float(det[0, 0, i, 2])
            if c > 0.4 and c > bestc:                    # CCTV faces are small/oblique
                bestc = c
                best = (max(0, int(det[0, 0, i, 3] * hw)), max(0, int(det[0, 0, i, 4] * hh)),
                        min(hw, int(det[0, 0, i, 5] * hw)), min(hh, int(det[0, 0, i, 6] * hh)))
        if best is None:
            return None, None, None, True               # no visible face
        x1, y1, x2, y2 = best
        face = head[y1:y2, x1:x2]
        if face.size == 0:
            return None, None, None, True
        fblob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), _MEAN, swapRB=False)
        with self.lock:
            self.gen.setInput(fblob); g = self.gen.forward()
            self.age.setInput(fblob); a = self.age.forward()
        gender = _GENDERS[int(np.argmax(g))]
        lo, hi = _AGE_RANGES[int(np.argmax(a))]
        age = int((lo + hi) / 2)
        return gender, age, _schema_bucket(age), False


DEMOGRAPHICS = Demographics()
