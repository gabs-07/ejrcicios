"""
Agregar un ejercicio nuevo a partir de tus propios videos.

Organiza los videos así (los nombres de los archivos no importan):

    mi_carpeta/
    ├── bien/   videos del ejercicio BIEN HECHO
    └── mal/    videos del ejercicio MAL HECHO

y ejecuta:
    python main.py agregar --ejercicio curl_biceps --nombre "Curl de biceps" --carpeta mi_carpeta

Esto:
  1. Copia los videos a datasets/videos/<ejercicio>/ con nombres únicos.
  2. Crea sus etiquetas (BIEN/MAL y split train/test 80/20) en
     datasets/etiquetas/etiquetas_propias.json, con el mismo formato que
     datos_limpios.json.
  3. Registra el ejercicio en datasets/etiquetas/ejercicios_propios.json
     con el siguiente slot libre (ejercicio_4, ejercicio_5, ...).
Después solo falta:  python main.py extraer --ejercicio <ejercicio>  y  entrenar.
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np

from . import config

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
FOLDER_ALIASES = {
    "BIEN": ("bien", "bien_hecho", "correcto", "good", "correct"),
    "MAL": ("mal", "mal_hecho", "incorrecto", "bad", "wrong", "incorrect"),
}


def _read(path, default):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def _find_subfolder(root, quality):
    for sub in root.iterdir():
        if sub.is_dir() and sub.name.lower() in FOLDER_ALIASES[quality]:
            return sub
    return None


def _next_slot():
    used = [int(s.split("_")[1]) for s in config.EXERCISE_SLOTS if re.fullmatch(r"ejercicio_\d+", s)]
    return f"ejercicio_{max(used + [0]) + 1}"


def add_exercise(key, nombre, carpeta, test_fraction=0.2, seed=config.SEED):
    if not re.fullmatch(r"[a-z0-9_]+", key):
        raise ValueError("--ejercicio debe ir en minúsculas, sin espacios ni acentos (ej. curl_biceps)")
    carpeta = Path(carpeta).expanduser()
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta {carpeta}")

    custom = _read(config.CUSTOM_EXERCISES_JSON, {})
    if key in config.EXERCISES and key not in custom:
        raise ValueError(f"'{key}' ya existe en el JSON original. Usa otro nombre.")

    subfolders = {q: _find_subfolder(carpeta, q) for q in ("BIEN", "MAL")}
    missing = [q for q, s in subfolders.items() if s is None]
    if missing:
        raise FileNotFoundError(
            f"En {carpeta} faltan las subcarpetas: {', '.join(m.lower() for m in missing)}.\n"
            "Crea 'bien/' y 'mal/' y reparte los videos en ellas.")

    dest = config.VIDEOS_DIR / key
    dest.mkdir(parents=True, exist_ok=True)
    labels = [r for r in _read(config.CUSTOM_LABELS_JSON, []) if r["ejercicio"] != key]
    rng = np.random.default_rng(seed)
    summary = {}
    for quality, sub in subfolders.items():
        videos = sorted(p for p in sub.rglob("*") if p.suffix.lower() in VIDEO_EXT)
        if not videos:
            raise FileNotFoundError(f"No hay videos en {sub}")
        n_test = max(1, int(round(test_fraction * len(videos)))) if len(videos) >= 3 else 0
        test_idx = set(rng.permutation(len(videos))[:n_test].tolist())
        for i, src in enumerate(videos):
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", src.stem)
            name = f"{key}_{quality.lower()}_{i:04d}_{stem}{src.suffix.lower()}"
            shutil.copy2(src, dest / name)
            labels.append({
                "video_path": f"./{name}",
                "labels": [f"{key} - {quality.lower()}"],
                "labels_descriptive": [f"{nombre} - {config.QUALITY_TEXT[quality]}"],
                "split": "test" if i in test_idx else "train",
                "ejercicio": key,
            })
        summary[quality] = (len(videos) - n_test, n_test)

    slot = custom.get(key, {}).get("slot") or _next_slot()
    custom[key] = {"nombre": nombre, "slot": slot}
    _write(config.CUSTOM_LABELS_JSON, labels)
    _write(config.CUSTOM_EXERCISES_JSON, custom)

    print(f"[agregar] '{nombre}' registrado como {key} -> datasets/{slot}.json")
    for q, (tr, te) in summary.items():
        print(f"          {config.QUALITY_TEXT[q]:10s}: {tr} train, {te} test")
    if min(tr + te for tr, te in summary.values()) < 20:
        print("          Aviso: con menos de ~20 videos por clase el modelo será poco confiable.")
    print(f"[agregar] Siguiente paso:  python main.py extraer --ejercicio {key}")
