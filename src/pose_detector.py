"""
Envoltura de MediaPipe Pose.

MediaPipe se usa EXCLUSIVAMENTE para obtener las coordenadas de las
articulaciones. No clasifica nada: la clasificación la hace la MLP propia.

Compatibilidad:
  * MediaPipe >= 0.10 con la API "Tasks" (PoseLandmarker). Es la única que
    existe a partir de la 0.10.30. Necesita el archivo pose_landmarker_*.task,
    que se descarga automáticamente la primera vez.
  * Si la API Tasks no está disponible y sí existe la API antigua
    mp.solutions.pose, se usa esa como respaldo.
"""
import time
import urllib.request

import cv2
import numpy as np

from . import config

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover
    raise ImportError("Instala MediaPipe:  pip install mediapipe") from exc

# Conexiones del esqueleto (índices de los 33 puntos de MediaPipe Pose)
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),          # hombros y brazos
    (11, 23), (12, 24), (23, 24),                              # torso
    (23, 25), (25, 27), (24, 26), (26, 28),                    # piernas
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),  # pies
    (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20),  # manos
]


def ensure_pose_model(path=config.POSE_MODEL_PATH, url=config.POSE_MODEL_URL):
    """Descarga el modelo de landmarks de MediaPipe si no existe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    print(f"[pose] Descargando modelo de landmarks de MediaPipe:\n       {url}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < 100_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "La descarga del modelo de MediaPipe falló. Descárgalo manualmente desde\n"
            f"  {url}\ny guárdalo como\n  {path}")
    tmp.replace(path)
    return path


def _has_tasks_api():
    try:
        from mediapipe.tasks.python import vision  # noqa: F401
        return True
    except Exception:
        return False


class PoseDetector:
    """
    Detector de pose para secuencias de video (archivo o cámara).

    process(frame_bgr, timestamp_ms) -> array (33, 4) [x, y, z, visibilidad] o None.
    Los timestamps deben ser crecientes dentro de una misma instancia.
    """

    def __init__(self, model_path=None,
                 min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
                 min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE):
        self._last_ts = -1
        if _has_tasks_api():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = ensure_pose_model(model_path or config.POSE_MODEL_PATH)
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            self.backend = "tasks"
        elif hasattr(mp, "solutions"):
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence)
            self.backend = "solutions"
        else:  # pragma: no cover
            raise RuntimeError("Esta versión de MediaPipe no ofrece PoseLandmarker ni mp.solutions.pose")

    def process(self, frame_bgr, timestamp_ms=None):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.backend == "tasks":
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = timestamp_ms
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = self._landmarker.detect_for_video(image, timestamp_ms)
            if not result.pose_landmarks:
                return None
            lms = result.pose_landmarks[0]
        else:
            result = self._pose.process(rgb)
            if result.pose_landmarks is None:
                return None
            lms = result.pose_landmarks.landmark
        def vis(p):
            v = getattr(p, "visibility", None)
            return 1.0 if v is None else float(v)
        return np.array([[p.x, p.y, p.z, vis(p)] for p in lms], dtype=np.float32)

    def close(self):
        if self.backend == "tasks":
            self._landmarker.close()
        else:
            self._pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def select_landmarks(all_landmarks):
    """De los 33 puntos de MediaPipe se quedan las 12 articulaciones del proyecto -> (12, 4)."""
    if all_landmarks is None:
        return None
    return all_landmarks[config.LANDMARK_IDS]


def draw_skeleton(image, all_landmarks, color=(0, 255, 0), joint_color=(0, 140, 255)):
    """Dibuja el esqueleto detectado sobre la imagen (in-place)."""
    if all_landmarks is None:
        return image
    h, w = image.shape[:2]
    pts = {i: (int(p[0] * w), int(p[1] * h)) for i, p in enumerate(all_landmarks)}
    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts and all_landmarks[a][3] > 0.3 and all_landmarks[b][3] > 0.3:
            cv2.line(image, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i in config.LANDMARK_IDS:
        if all_landmarks[i][3] > 0.3:
            cv2.circle(image, pts[i], 6, joint_color, -1, cv2.LINE_AA)
            cv2.circle(image, pts[i], 6, (255, 255, 255), 1, cv2.LINE_AA)
    return image
