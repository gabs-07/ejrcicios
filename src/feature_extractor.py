"""
Conversión de landmarks de MediaPipe en el vector de entrada de la MLP.

Por fotograma (52 valores):
  * 24 coordenadas normalizadas (x, y) de las 12 articulaciones,
    centradas en el punto medio de las caderas y divididas por la
    longitud del torso (invariante a posición, distancia y tamaño).
  * 8 ángulos articulares (codos, hombros, caderas, rodillas) / 180.
  * 4 distancias normalizadas: muñeca-muñeca, codo-codo, rodilla-rodilla,
    tobillo-tobillo.
  * 1 altura de la cadera (y / longitud del torso) para medir el rebote
    vertical (saltos). En la ventana se usa relativa a su mediana.
  * 15 características 3D (usando también la profundidad z de MediaPipe), que
    cambian mucho menos con el ángulo de la cámara: 8 ángulos y 4 distancias
    en 3D, inclinación del tronco, separación rodillas/tobillos y altura de
    las muñecas respecto a los hombros.

Por ventana de WINDOW_SIZE fotogramas (vector que recibe la MLP, 265 valores):
  * percentiles 10, 50 y 90, desviación estándar y velocidad media |Δ| de cada
    una de las 52 características (260 valores). Los percentiles son más
    robustos que el mínimo/máximo frente a fotogramas mal detectados.
  * 5 correlaciones de coordinación dentro de la ventana (brazos vs piernas,
    izquierda vs derecha). Detectan errores de sincronía que las estadísticas
    por separado no ven (p. ej. abrir piernas mientras se cierran brazos).
Así una MLP (que no tiene memoria) recibe información del movimiento completo
y no solo de una postura aislada.
"""
import numpy as np

from . import config

_IDX = {name: i for i, name in enumerate(config.LANDMARK_NAMES)}

# (punto A, vértice, punto C) para cada ángulo
ANGLES = [
    ("hombro_izq", "codo_izq", "muneca_izq"),     # codo izquierdo
    ("hombro_der", "codo_der", "muneca_der"),     # codo derecho
    ("codo_izq", "hombro_izq", "cadera_izq"),     # hombro izquierdo (abducción del brazo)
    ("codo_der", "hombro_der", "cadera_der"),     # hombro derecho
    ("hombro_izq", "cadera_izq", "rodilla_izq"),  # cadera izquierda
    ("hombro_der", "cadera_der", "rodilla_der"),  # cadera derecha
    ("cadera_izq", "rodilla_izq", "tobillo_izq"), # rodilla izquierda
    ("cadera_der", "rodilla_der", "tobillo_der"), # rodilla derecha
]
DISTANCES = [
    ("muneca_izq", "muneca_der"),
    ("codo_izq", "codo_der"),
    ("rodilla_izq", "rodilla_der"),
    ("tobillo_izq", "tobillo_der"),
]
STATS = ["p10", "p50", "p90", "std", "vel"]
# pares (característica A, característica B) cuya correlación se calcula en la ventana
CORRELATIONS = [
    ("ang_hombro_izq", "dist_tobillo_izq_tobillo_der"),  # brazo izq vs apertura de piernas
    ("ang_hombro_der", "dist_tobillo_izq_tobillo_der"),  # brazo der vs apertura de piernas
    ("dist_muneca_izq_muneca_der", "dist_tobillo_izq_tobillo_der"),
    ("ang_hombro_izq", "ang_hombro_der"),                # simetría de brazos
    ("ang_rodilla_izq", "ang_rodilla_der"),              # simetría de piernas
]

FEATURES_3D = ([f"ang3d_{v}" for _, v, _ in ANGLES]
               + [f"dist3d_{a}_{b}" for a, b in DISTANCES]
               + ["inclinacion_tronco", "rodillas_sobre_tobillos", "altura_munecas"])

N_LANDMARKS = len(config.LANDMARK_NAMES)
N_FRAME_FEATURES = N_LANDMARKS * 2 + len(ANGLES) + len(DISTANCES) + 1 + len(FEATURES_3D)  # 52
N_WINDOW_FEATURES = N_FRAME_FEATURES * len(STATS) + len(CORRELATIONS)                      # 265

# Permutación izquierda <-> derecha para la aumentación por espejo
FLIP_PERM = np.array([
    _IDX[n.replace("_izq", "_TMP").replace("_der", "_izq").replace("_TMP", "_der")]
    for n in config.LANDMARK_NAMES
])


def frame_feature_names():
    names = [f"{n}_{c}" for n in config.LANDMARK_NAMES for c in ("x", "y")]
    names += [f"ang_{v}" for _, v, _ in ANGLES]
    names += [f"dist_{a}_{b}" for a, b in DISTANCES]
    names += ["cadera_y"]
    names += FEATURES_3D
    return names


def window_feature_names():
    return ([f"{s}_{f}" for s in STATS for f in frame_feature_names()]
            + [f"corr_{a}__{b}" for a, b in CORRELATIONS])


_FN = frame_feature_names()
_RELATIVE_COLS = [_FN.index("cadera_y")]
_CORR_IDX = [(_FN.index(a), _FN.index(b)) for a, b in CORRELATIONS]


def _angle(a, b, c):
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _angles_3d(p):
    """Ángulos en 3D para todos los fotogramas a la vez. p: (12, 3)"""
    return [_angle(p[_IDX[a]], p[_IDX[b]], p[_IDX[c]]) / 180.0 for a, b, c in ANGLES]


def _features_3d(lm, aspect):
    """15 características que usan x, y, z (menos sensibles al ángulo de la cámara)."""
    if lm.shape[1] < 3:
        return np.zeros(len(FEATURES_3D))
    p = lm[:, :3].copy()
    p[:, 0] *= aspect          # x y z de MediaPipe están normalizados por el ancho
    p[:, 2] *= aspect
    hip = (p[_IDX["cadera_izq"]] + p[_IDX["cadera_der"]]) / 2
    sh = (p[_IDX["hombro_izq"]] + p[_IDX["hombro_der"]]) / 2
    torso = np.linalg.norm(sh - hip)
    if torso < 1e-4:
        return np.zeros(len(FEATURES_3D))
    angles = _angles_3d(p)
    dists = [np.linalg.norm(p[_IDX[a]] - p[_IDX[b]]) / torso for a, b in DISTANCES]
    trunk = sh - hip
    incl = np.degrees(np.arccos(np.clip(-trunk[1] / np.linalg.norm(trunk), -1, 1))) / 180.0
    knees = np.linalg.norm(p[_IDX["rodilla_izq"]] - p[_IDX["rodilla_der"]])
    ankles = np.linalg.norm(p[_IDX["tobillo_izq"]] - p[_IDX["tobillo_der"]])
    ratio = min(knees / (ankles + 1e-6), 3.0)
    wrists = ((p[_IDX["muneca_izq"], 1] + p[_IDX["muneca_der"], 1]) / 2 - sh[1]) / torso
    return np.array(angles + dists + [incl, ratio, wrists])


def frame_features(landmarks, aspect):
    """
    landmarks: array (12, >=2) con x, y normalizados de MediaPipe (0-1).
    aspect: ancho / alto del fotograma (corrige que x e y estén en escalas distintas).
    Devuelve un vector (52,) o None si el esqueleto es degenerado.
    """
    if landmarks is None:
        return None
    lm = np.asarray(landmarks, dtype=np.float64)
    pts = np.stack([lm[:, 0] * aspect, lm[:, 1]], axis=1)  # (12, 2) en unidades proporcionales

    hip_mid = (pts[_IDX["cadera_izq"]] + pts[_IDX["cadera_der"]]) / 2
    sh_mid = (pts[_IDX["hombro_izq"]] + pts[_IDX["hombro_der"]]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid)
    if torso < 1e-4:
        return None

    norm = (pts - hip_mid) / torso
    angles = [_angle(pts[_IDX[a]], pts[_IDX[b]], pts[_IDX[c]]) / 180.0 for a, b, c in ANGLES]
    dists = [np.linalg.norm(pts[_IDX[a]] - pts[_IDX[b]]) / torso for a, b in DISTANCES]
    hip_y = hip_mid[1] / torso
    f3d = _features_3d(lm, aspect)
    return np.concatenate([norm.ravel(), angles, dists, [hip_y], f3d]).astype(np.float32)


def sequence_frame_features(sequence, aspect):
    """sequence: lista de (12,4) o None. Devuelve (T, 52) con NaN en fotogramas sin persona."""
    out = np.full((len(sequence), N_FRAME_FEATURES), np.nan, dtype=np.float32)
    for t, lm in enumerate(sequence):
        f = frame_features(lm, aspect)
        if f is not None:
            out[t] = f
    return out


def window_features(frame_feats, min_valid_fraction=config.MIN_VALID_FRACTION):
    """
    frame_feats: (T, 52) con NaN en fotogramas inválidos.
    Devuelve el vector (265,) de la ventana o None si hay pocos fotogramas válidos.
    """
    frame_feats = np.asarray(frame_feats, dtype=np.float32)
    valid = ~np.isnan(frame_feats).any(axis=1)
    if valid.sum() < max(2, int(np.ceil(min_valid_fraction * len(frame_feats)))):
        return None
    f = frame_feats[valid].astype(np.float64)
    f[:, _RELATIVE_COLS] -= np.median(f[:, _RELATIVE_COLS], axis=0)  # posición absoluta no importa
    vel = np.abs(np.diff(f, axis=0)).mean(axis=0)
    corrs = []
    for a, b in _CORR_IDX:
        xa, xb = f[:, a] - f[:, a].mean(), f[:, b] - f[:, b].mean()
        den = np.sqrt((xa ** 2).sum() * (xb ** 2).sum())
        corrs.append(float((xa * xb).sum() / den) if den > 1e-9 else 0.0)
    p10, p50, p90 = np.percentile(f, [10, 50, 90], axis=0)
    return np.concatenate([p10, p50, p90, f.std(0), vel, corrs]).astype(np.float32)


def feature_subset(kind="todo"):
    """
    Índices del vector de ventana que usa una MLP de calidad.
      "todo"       : las 265 características.
      "2d"         : todo menos las medidas 3D (la profundidad z de MediaPipe es
                     ruidosa; mejor para videos grabados siempre de frente).
      "invariante" : sin coordenadas x/y (que dependen de dónde está la cámara);
                     solo ángulos, distancias, medidas 3D, rebote y correlaciones.
                     Recomendado para videos grabados desde varios ángulos.
      "3d"         : solo las 15 medidas 3D.
    """
    names = window_feature_names()
    if kind == "todo":
        return np.arange(len(names))
    if kind == "2d":
        return np.array([i for i, n in enumerate(names)
                         if n.startswith("corr_") or n.split("_", 1)[1] not in FEATURES_3D])
    keep = []
    for i, n in enumerate(names):
        if n.startswith("corr_"):
            if kind == "invariante":
                keep.append(i)
            continue
        base = n.split("_", 1)[1]
        if base in FEATURES_3D:
            keep.append(i)
        elif kind == "invariante" and (base.startswith(("ang_", "dist_")) or base == "cadera_y"):
            keep.append(i)
    if not keep:
        raise ValueError(f"Tipo de características desconocido: {kind}")
    return np.array(keep)


def motion_level(frame_feats):
    """Cuánto se mueve la persona: grados por fotograma de los 8 ángulos articulares (2D)."""
    f = np.asarray(frame_feats, dtype=np.float64)
    f = f[~np.isnan(f).any(axis=1)]
    if len(f) < 3:
        return 0.0
    cols = [frame_feature_names().index(f"ang_{v}") for _, v, _ in ANGLES]
    return float(np.abs(np.diff(f[:, cols], axis=0)).mean() * 180.0)


def flip_sequence(sequence):
    """Espejo horizontal: x -> 1 - x e intercambio izquierda/derecha."""
    flipped = []
    for lm in sequence:
        if lm is None:
            flipped.append(None)
            continue
        arr = np.array(lm, dtype=np.float32)[FLIP_PERM]
        arr[:, 0] = 1.0 - arr[:, 0]
        flipped.append(arr)
    return flipped


def video_windows(sequence, aspect, window=config.WINDOW_SIZE, stride=config.WINDOW_STRIDE):
    """Divide la secuencia de un video en ventanas deslizantes -> (N, 265)."""
    ff = sequence_frame_features(sequence, aspect)
    T = len(ff)
    starts = list(range(0, max(T - window, 0) + 1, stride)) if T >= window else [0]
    windows = []
    for s in starts:
        w = window_features(ff[s:s + window])
        if w is not None:
            windows.append(w)
    if not windows:
        return np.zeros((0, N_WINDOW_FEATURES), dtype=np.float32)
    return np.stack(windows)
