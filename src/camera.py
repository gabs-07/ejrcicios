"""
Detección en tiempo real con la cámara web (o con un archivo de video).

Flujo por fotograma:
  cámara -> MediaPipe (landmarks) -> 12 articulaciones -> búfer de 4 s
  -> vector de 265 características -> MLP propia -> suavizado -> pantalla

Teclas:  q / ESC = salir   r = reiniciar búfer   m = activar/desactivar espejo
"""
import time
import unicodedata
from collections import deque

import cv2
import numpy as np

from . import config
from . import feature_extractor as fe
from .mlp_model import ExerciseModel
from .pose_detector import PoseDetector, draw_skeleton, select_landmarks

GREEN = (60, 200, 60)
RED = (40, 40, 230)
YELLOW = (0, 200, 255)
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)


class ExerciseClassifier:
    """Carga el modelo guardado (MLP de ejercicio + MLPs de calidad) y clasifica ventanas."""

    def __init__(self, weights_path=config.WEIGHTS_PATH):
        if not weights_path.exists():
            raise FileNotFoundError(
                f"No existe {weights_path}. Entrena primero:  python main.py entrenar")
        self.model = ExerciseModel.load(weights_path)
        meta = self.model.meta
        self.class_names = self.model.class_names
        self.exercise_keys = self.model.exercise_keys
        self.window_size = int(meta.get("window_size", config.WINDOW_SIZE))
        self.sample_fps = float(meta.get("sample_fps", config.SAMPLE_FPS))
        self.motion_threshold = float(meta.get("motion_threshold", 0.0))
        self.quality_accuracy = meta.get("precision_calidad_test", {})

    def predict(self, landmark_window, aspect):
        """
        landmark_window: lista de (12,4) o None.
        Devuelve (probabilidades, estado) con estado en {"ok", "quieto", "invalido"}.
        """
        ff = fe.sequence_frame_features(landmark_window, aspect)
        vec = fe.window_features(ff)
        if vec is None:
            return None, "invalido"
        if fe.motion_level(ff) < self.motion_threshold:
            return None, "quieto"
        return self.model.predict_proba(vec[None, :])[0], "ok"

    def interpret(self, probs):
        """
        Devuelve (ejercicio, calidad, confianza_ejercicio, confianza_calidad, confianza_clase).
        El ejercicio es el que suma más probabilidad (BIEN + MAL); la calidad es la
        más probable dentro de ese ejercicio.
        """
        ex_probs = probs.reshape(len(self.exercise_keys), 2)
        ex_total = ex_probs.sum(axis=1)
        e = int(ex_total.argmax())
        q = int(ex_probs[e].argmax())
        conf_q = float(ex_probs[e, q] / max(ex_total[e], 1e-9))
        return (self.exercise_keys[e], config.QUALITY_LABELS[q],
                float(ex_total[e]), conf_q, float(ex_probs[e, q]))


def _ascii(txt):
    """OpenCV no dibuja acentos ni ñ: se reemplazan por su letra base."""
    return unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode("ascii")


def _text(img, txt, org, scale=0.7, color=WHITE, thick=2, bg=True):
    """Texto legible sobre cualquier fondo (rectángulo oscuro detrás, válido en OpenCV 4 y 5)."""
    txt = _ascii(txt)
    if bg:
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + base + 2), (25, 25, 25), -1)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_panel(img, clf, probs, state, fps, buf_fill):
    h, w = img.shape[:2]
    n = len(clf.class_names)
    panel_h = 150 + 24 * n
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (min(w - 10, 435), 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    if state == "sin_persona":
        _text(img, "No se detecta a la persona", (25, 45), 0.7, YELLOW, bg=False)
    elif state == "quieto":
        _text(img, "Esperando movimiento...", (25, 45), 0.7, YELLOW, bg=False)
        _text(img, "Empieza el ejercicio", (25, 80), 0.6, GRAY, 1, bg=False)
    elif state == "cargando" or probs is None:
        _text(img, f"Analizando movimiento... {int(buf_fill*100)}%", (25, 45), 0.7, YELLOW, bg=False)
    if probs is not None and state == "ok":
        ex, q, conf_ex, conf_q, conf_cls = clf.interpret(probs)
        if conf_ex < config.EXERCISE_CONFIDENCE_THRESHOLD:
            _text(img, "Ejercicio no reconocido", (25, 45), 0.75, YELLOW, bg=False)
            _text(img, f"(mas parecido: {config.EXERCISES[ex]['nombre']} {conf_ex*100:.0f}%)",
                  (25, 80), 0.55, GRAY, 1, bg=False)
            return _footer(img, fps)
        color = GREEN if q == "BIEN" else RED
        acc = clf.quality_accuracy.get(ex)
        unreliable = acc is not None and acc < config.RELIABLE_QUALITY_ACCURACY
        if conf_q < config.CONFIDENCE_THRESHOLD or unreliable:
            color = YELLOW
        _text(img, f"Ejercicio: {config.EXERCISES[ex]['nombre']}", (25, 45), 0.75, WHITE, bg=False)
        _text(img, config.QUALITY_TEXT[q], (25, 90), 1.2, color, 3, bg=False)
        if unreliable:
            _text(img, f"Poco confiable (acierta {acc*100:.0f}% en prueba)", (25, 125), 0.55, YELLOW, 1, bg=False)
        else:
            _text(img, f"Confianza: {conf_q*100:.1f}%", (25, 125), 0.7, color, bg=False)
    if probs is not None:
        for i, c in enumerate(clf.class_names):
            ex, q = c.split(":")
            y = 150 + 24 * i
            label = _ascii(f"{config.EXERCISES[ex]['nombre'][:16]} {q}")
            cv2.putText(img, label, (25, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)
            x0, x1 = 225, 415
            cv2.rectangle(img, (x0, y), (x1, y + 14), (70, 70, 70), -1)
            cv2.rectangle(img, (x0, y), (x0 + int((x1 - x0) * probs[i]), y + 14),
                          GREEN if q == "BIEN" else RED, -1)
            cv2.putText(img, f"{probs[i]*100:4.0f}%", (x1 - 45, y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
    return _footer(img, fps)


def _footer(img, fps):
    h, w = img.shape[:2]
    _text(img, f"FPS: {fps:4.1f}", (w - 130, h - 15), 0.55, GRAY, 1)
    _text(img, "q: salir  r: reiniciar  m: espejo", (15, h - 15), 0.5, GRAY, 1)
    return img


def run(source=None, mirror=None, weights_path=config.WEIGHTS_PATH, window_name="Detector de ejercicios MLP"):
    """
    source: índice de cámara (int) o ruta a un video. Por defecto la cámara config.CAMERA_INDEX.
    mirror: voltear horizontalmente (por defecto sí para cámara, no para video).
    """
    clf = ExerciseClassifier(weights_path)
    source = config.CAMERA_INDEX if source is None else source
    is_file = not isinstance(source, int)
    mirror = (not is_file) if mirror is None else mirror

    cap = cv2.VideoCapture(str(source) if is_file else source)
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir la fuente de video: {source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    buffer = deque(maxlen=clf.window_size)
    probs_ema, state = None, "cargando"
    sample_period = 1.0 / clf.sample_fps
    last_sample_t = -1e9
    n_samples, frame_idx = 0, 0
    fps, t_prev = 0.0, time.time()

    print("[camara] Iniciando. Pulsa 'q' para salir.")
    with PoseDetector() as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            # tiempo del fotograma: real en cámara, según FPS en archivos de video
            t_frame = frame_idx / src_fps if is_file else time.time()
            frame_idx += 1

            all_lm = det.process(frame, int(t_frame * 1000))
            draw_skeleton(frame, all_lm)

            if t_frame - last_sample_t >= sample_period * 0.95:
                last_sample_t = t_frame
                buffer.append(select_landmarks(all_lm))
                n_samples += 1
                recent = list(buffer)[-max(3, clf.window_size // 5):]
                if all(x is None for x in recent):
                    state, probs_ema = "sin_persona", None
                elif len(buffer) < clf.window_size:
                    state = "cargando"
                elif n_samples % config.PREDICT_EVERY == 0:
                    aspect = frame.shape[1] / frame.shape[0]
                    p, st = clf.predict(list(buffer), aspect)
                    if st == "quieto":
                        state, probs_ema = "quieto", None
                    elif p is not None:
                        a = config.EMA_ALPHA
                        probs_ema = p if probs_ema is None else a * probs_ema + (1 - a) * p
                        state = "ok"

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            draw_panel(frame, clf, probs_ema, state, fps, len(buffer) / clf.window_size)
            cv2.imshow(window_name, frame)

            delay = max(1, int(1000 / src_fps)) if is_file else 1
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                buffer.clear(); probs_ema = None; state = "cargando"
            if key == ord("m"):
                mirror = not mirror
    cap.release()
    cv2.destroyAllWindows()
