"""
Lectura del JSON de etiquetas, conversión a BIEN/MAL y construcción de los
conjuntos de entrenamiento / validación / prueba a partir de los datasets
procesados (datasets/ejercicio_N.json).

Estructura REAL del JSON de etiquetas (datos_limpios.json): una lista de objetos
    {
      "video_path": "./00228434.mp4",
      "labels": ["jumping jacks - speed=0.50 rps", "jumping jacks - arms_rom=3.0", ...],
      "labels_descriptive": [...],
      "split": "train" | "test",
      "ejercicio": "saltos_tijera" | "sentadilla" | "zancada" | "lagartija"
    }
No trae coordenadas: las coordenadas se obtienen de los videos con MediaPipe
(src/build_dataset.py) y se guardan en datasets/ejercicio_N.json.
"""
import json
import re
from collections import Counter, defaultdict

import numpy as np

from . import config
from . import feature_extractor as fe

_NUM_RE = re.compile(r"^([a-z_]+)=([0-9.]+)")


# ---------------------------------------------------------------------------
# Etiquetas
# ---------------------------------------------------------------------------
def load_labels_json(path=config.LABELS_JSON):
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    if config.CUSTOM_LABELS_JSON.exists():
        with open(config.CUSTOM_LABELS_JSON, encoding="utf-8") as f:
            records += json.load(f)
    return records


def _suffixes(labels):
    """'jumping jacks - arms_rom=3.0' -> 'arms_rom=3.0'"""
    return [l.split(" - ", 1)[1].strip().lower() if " - " in l else l.strip().lower() for l in labels]


def parse_numeric(labels):
    """Extrae los valores numéricos: {'arms_rom': 3.0, 'legs_rom': 2.0, 'speed': 0.5}"""
    out = {}
    for s in _suffixes(labels):
        m = _NUM_RE.match(s)
        if m:
            out[m.group(1)] = float(m.group(2).rstrip("."))
    return out


def assign_quality(labels, exercise_key):
    """Convierte las etiquetas originales en 'BIEN', 'MAL' o None (ambiguo, se descarta)."""
    rule = config.EXERCISES[exercise_key]
    suf = set(_suffixes(labels))
    nums = parse_numeric(labels)

    if suf & set(rule["mal"]):
        return "MAL"
    for key, thr in rule["umbrales_mal"].items():
        if key in nums and nums[key] <= thr:
            return "MAL"
    if suf & set(rule["bien"]):
        return "BIEN"
    ub = rule["umbrales_bien"]
    if ub and all(k in nums and nums[k] >= thr for k, thr in ub.items()):
        return "BIEN"
    return None


def label_summary(records, exercise_key):
    """Resumen de cuántos videos quedan BIEN / MAL / descartados por split."""
    c = Counter()
    for r in records:
        if r["ejercicio"] == exercise_key:
            c[(r["split"], assign_quality(r["labels"], exercise_key) or "DESCARTADO")] += 1
    return c


# ---------------------------------------------------------------------------
# Datasets procesados
# ---------------------------------------------------------------------------
def processed_path(slot):
    return config.DATASETS_DIR / f"{slot}.json"


def load_processed(slot):
    with open(processed_path(slot), encoding="utf-8") as f:
        return json.load(f)


def available_slots():
    """Slots (ejercicio_1, ejercicio_2, ...) cuyo dataset procesado existe y tiene videos BIEN y MAL."""
    slots = []
    for s in config.EXERCISE_SLOTS:
        if not processed_path(s).exists():
            continue
        quals = {v.get("calidad") for v in load_processed(s).get("videos", [])}
        if {"BIEN", "MAL"} <= quals:
            slots.append(s)
        else:
            print(f"[datos] Se omite {s}.json: no tiene videos BIEN y MAL")
    return slots


def build_class_names(exercise_keys):
    """Una clase por (ejercicio, calidad): ['saltos_tijera:BIEN', 'saltos_tijera:MAL', ...]"""
    return [f"{ex}:{q}" for ex in exercise_keys for q in config.QUALITY_LABELS]


def _to_sequence(frames):
    return [None if fr is None else np.asarray(fr, dtype=np.float32) for fr in frames]


def _stratified_val_split(videos, frac, rng):
    """Separa videos de 'train' en train/val sin mezclar ventanas de un mismo video."""
    by_label = defaultdict(list)
    for v in videos:
        by_label[v["calidad"]].append(v)
    train, val = [], []
    for items in by_label.values():
        idx = rng.permutation(len(items))
        n_val = max(1, int(round(frac * len(items)))) if len(items) > 1 else 0
        val += [items[i] for i in idx[:n_val]]
        train += [items[i] for i in idx[n_val:]]
    return train, val


def load_dataset(slots=None, val_fraction=config.VAL_FRACTION, seed=config.SEED,
                 augment=config.FLIP_AUGMENTATION, verbose=True):
    """
    Carga todos los datasets procesados disponibles y devuelve:
        data = {
          "train": (X, y, video_ids), "val": (...), "test": (...),
          "class_names": [...], "exercise_keys": [...]
        }
    X: (N, 265) vectores de ventana; y: índices de clase.
    """
    slots = slots or available_slots()
    if not slots:
        raise FileNotFoundError(
            "No hay datasets procesados en datasets/. Ejecuta primero:\n"
            "  python main.py extraer --ejercicio saltos_tijera")

    rng = np.random.default_rng(seed)
    exercise_keys = [config.EXERCISE_SLOTS[s] for s in slots]
    class_names = build_class_names(exercise_keys)
    cls_index = {c: i for i, c in enumerate(class_names)}

    parts = {"train": [], "val": [], "test": []}
    for slot in slots:
        ds = load_processed(slot)
        ex = ds["ejercicio"]
        vids = [v for v in ds["videos"] if v.get("calidad") in config.QUALITY_LABELS]
        train_v = [v for v in vids if v["split"] == "train"]
        test_v = [v for v in vids if v["split"] == "test"]
        tr, va = _stratified_val_split(train_v, val_fraction, rng)
        for name, group in (("train", tr), ("val", va), ("test", test_v)):
            for v in group:
                parts[name].append((ex, v))

    data = {"class_names": class_names, "exercise_keys": exercise_keys}
    for name, items in parts.items():
        X, y, ids = [], [], []
        for ex, v in items:
            seq = _to_sequence(v["frames"])
            label = cls_index[f"{ex}:{v['calidad']}"]
            seqs = [seq, fe.flip_sequence(seq)] if (augment and name == "train") else [seq]
            for s in seqs:
                w = fe.video_windows(s, v["aspecto"])
                X.append(w)
                y += [label] * len(w)
                ids += [v["video_id"]] * len(w)
        X = np.concatenate(X) if X else np.zeros((0, fe.N_WINDOW_FEATURES), np.float32)
        data[name] = (X.astype(np.float32), np.array(y, dtype=np.int64), np.array(ids))
        if verbose:
            cnt = Counter(class_names[i] for i in y)
            print(f"[datos] {name:5s}: {len(items):4d} videos -> {len(y):6d} ventanas  {dict(cnt)}")
    return data


# ---------------------------------------------------------------------------
# Normalización (z-score) calculada solo con entrenamiento
# ---------------------------------------------------------------------------
def fit_standardizer(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X, mean, std):
    return ((X - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# Verificación de la interpretación de las etiquetas de rango de movimiento
# ---------------------------------------------------------------------------
def rom_report(slot="ejercicio_1"):
    """
    Comprueba con los landmarks reales si un valor *_rom más alto significa
    más amplitud de movimiento (supuesto de las reglas BIEN/MAL).
    Para saltos de tijera compara arms_rom con el rango del ángulo del hombro
    y legs_rom con el rango de la separación de tobillos.
    """
    ds = load_processed(slot)
    names = fe.frame_feature_names()
    i_sh = [names.index("ang_hombro_izq"), names.index("ang_hombro_der")]
    i_an = names.index("dist_tobillo_izq_tobillo_der")
    arms, legs = defaultdict(list), defaultdict(list)
    for v in ds["videos"]:
        ff = fe.sequence_frame_features(_to_sequence(v["frames"]), v["aspecto"])
        ff = ff[~np.isnan(ff).any(axis=1)]
        if len(ff) < 10:
            continue
        nums = parse_numeric(v["etiquetas_originales"])
        sh = ff[:, i_sh].mean(axis=1) * 180
        an = ff[:, i_an]
        if "arms_rom" in nums:
            arms[nums["arms_rom"]].append(np.percentile(sh, 95) - np.percentile(sh, 5))
        if "legs_rom" in nums:
            legs[nums["legs_rom"]].append(np.percentile(an, 95) - np.percentile(an, 5))
    print("arms_rom -> rango medio del ángulo de hombros (grados)")
    for k in sorted(arms):
        print(f"   {k:4.1f}: {np.mean(arms[k]):6.1f}   (n={len(arms[k])})")
    print("legs_rom -> rango medio de separación de tobillos (longitudes de torso)")
    for k in sorted(legs):
        print(f"   {k:4.1f}: {np.mean(legs[k]):6.3f}   (n={len(legs[k])})")
    print("Si los valores crecen con el número, la regla 'rom alto = BIEN' es correcta.")
    return arms, legs
