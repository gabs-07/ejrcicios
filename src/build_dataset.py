"""
Construcción de datasets/ejercicio_N.json a partir de los videos.

Para cada video del JSON de etiquetas que pertenece al ejercicio:
  1. Se lee el video con OpenCV y se muestrea a SAMPLE_FPS.
  2. MediaPipe Pose extrae los 33 landmarks y se conservan las 12 articulaciones.
  3. Se calcula la clase BIEN/MAL con la regla de config.EXERCISES.
  4. Se guarda todo en JSON (coordenadas crudas, para poder cambiar las
     características sin volver a procesar los videos).

Formato de salida:
{
  "ejercicio": "saltos_tijera",
  "slot": "ejercicio_1",
  "fps_muestreo": 15,
  "landmarks": ["hombro_izq", ...],            # orden de las 12 articulaciones
  "formato_frame": "[[x, y, z, visibilidad] x 12] o null si no hay persona",
  "videos": [
     {"video_id": "00228434", "split": "train", "calidad": "BIEN" | "MAL" | null,
      "etiquetas_originales": [...], "aspecto": 1.333, "fps_origen": 30.0,
      "frames": [[[x,y,z,v], ...12], null, ...]}
  ]
}
El proceso es reanudable: si se interrumpe, al volver a ejecutarlo continúa
con los videos que faltan.
"""
import json
import os
import time
from pathlib import Path

import cv2

from . import config
from .data_loader import assign_quality, load_labels_json, processed_path
from .pose_detector import PoseDetector, select_landmarks


def slot_for(exercise_key):
    for slot, ex in config.EXERCISE_SLOTS.items():
        if ex == exercise_key:
            return slot
    raise ValueError(f"'{exercise_key}' no está asignado a ningún slot en config.EXERCISE_SLOTS")


def extract_video_landmarks(video_path, sample_fps=config.SAMPLE_FPS):
    """Devuelve (frames, aspecto, fps_origen). frames: lista de (12,4) o None."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"No se pudo abrir {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / sample_fps)))
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1
    frames = []
    idx = 0
    # Instancia nueva por video: el seguimiento temporal no se mezcla entre videos
    with PoseDetector() as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                lm = select_landmarks(det.process(frame, int(idx * 1000 / src_fps)))
                frames.append(None if lm is None else [[round(float(v), 4) for v in p] for p in lm])
            idx += 1
    cap.release()
    return frames, float(w) / float(h), float(src_fps)


def _index_videos(videos_dir):
    index = {}
    for root, _, files in os.walk(videos_dir):
        for f in files:
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                index.setdefault(f, Path(root) / f)
    return index


def _save(path, payload):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    tmp.replace(path)


def build(exercise_key, videos_dir=None, labels_json=config.LABELS_JSON,
          limit=None, overwrite=False, save_every=20):
    if exercise_key not in config.EXERCISES:
        raise ValueError(f"Ejercicio desconocido: {exercise_key}. Opciones: {list(config.EXERCISES)}")
    slot = slot_for(exercise_key)
    out_path = processed_path(slot)
    videos_dir = Path(videos_dir or config.VIDEOS_DIR)

    records = [r for r in load_labels_json(labels_json) if r["ejercicio"] == exercise_key]
    index = _index_videos(videos_dir)
    todo = [r for r in records if os.path.basename(r["video_path"]) in index]
    missing = len(records) - len(todo)
    print(f"[extraer] {exercise_key}: {len(records)} registros en el JSON, "
          f"{len(todo)} con video en {videos_dir}, {missing} sin video (se omiten)")
    if not todo:
        print("[extraer] No hay videos de este ejercicio: no se crea ningún archivo.\n"
              f"          Copia sus videos en {videos_dir}/{exercise_key}/ (con los mismos nombres "
              "que en el JSON, p. ej. 00228016.mp4) y vuelve a ejecutar.")
        return None
    if limit:
        todo = todo[:limit]

    payload = {
        "ejercicio": exercise_key,
        "slot": slot,
        "fps_muestreo": config.SAMPLE_FPS,
        "landmarks": config.LANDMARK_NAMES,
        "landmark_ids_mediapipe": config.LANDMARK_IDS,
        "formato_frame": "[[x, y, z, visibilidad] x 12] o null si no hay persona",
        "videos": [],
    }
    done = set()
    if out_path.exists() and not overwrite:
        with open(out_path, encoding="utf-8") as f:
            payload = json.load(f)
        done = {v["video_id"] for v in payload["videos"]}
        print(f"[extraer] Reanudando: {len(done)} videos ya procesados en {out_path.name}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pending = [r for r in todo if Path(r["video_path"]).stem not in done]
    t0 = time.time()
    for i, r in enumerate(pending, 1):
        name = os.path.basename(r["video_path"])
        try:
            frames, aspect, fps = extract_video_landmarks(index[name])
        except Exception as exc:
            print(f"   ! {name}: {exc}")
            continue
        detected = sum(f is not None for f in frames)
        payload["videos"].append({
            "video_id": Path(name).stem,
            "split": r["split"],
            "calidad": assign_quality(r["labels"], exercise_key),
            "etiquetas_originales": r["labels"],
            "aspecto": round(aspect, 4),
            "fps_origen": fps,
            "frames": frames,
        })
        el = time.time() - t0
        eta = el / i * (len(pending) - i)
        print(f"   [{i}/{len(pending)}] {name}: {len(frames)} fotogramas, "
              f"persona en {detected}  (restante ~{eta/60:.1f} min)")
        if i % save_every == 0:
            _save(out_path, payload)
    _save(out_path, payload)

    from collections import Counter
    c = Counter((v["split"], v["calidad"] or "DESCARTADO") for v in payload["videos"])
    print(f"[extraer] Guardado {out_path}  ({len(payload['videos'])} videos)")
    for k in sorted(c):
        print(f"           {k[0]:5s} {k[1]:10s} {c[k]}")
    return out_path
