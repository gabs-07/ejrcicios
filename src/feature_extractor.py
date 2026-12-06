"""
Conversión de landmarks de MediaPipe en el vector de entrada de la MLP.

Por fotograma (37 valores):
  * 24 coordenadas normalizadas (x, y) de las 12 articulaciones,
    centradas en el punto medio de las caderas y divididas por la
    longitud del torso (invariante a posición, distancia y tamaño).
  * 8 ángulos articulares (codos, hombros, caderas, rodillas) / 180.
  * 4 distancias normalizadas: muñeca-muñeca, codo-codo, rodilla-rodilla,
    tobillo-tobillo.
  * 1 altura de la cadera (y / longitud del torso) para medir el rebote
    vertical (saltos). En la ventana se usa relativa a su mediana.

Por ventana de WINDOW_SIZE fotogramas (vector que recibe la MLP, 190 valores):
  * media, desviación estándar, mínimo, máximo y velocidad media |Δ| de cada
    una de las 37 características (185 valores).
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
STATS = ["media", "std", "min", "max", "vel"]
# pares (característica A, característica B) cuya correlación se calcula en la ventana
CORRELATIONS = [
    ("ang_hombro_izq", "dist_tobillo_izq_tobillo_der"),  # brazo izq vs apertura de piernas
    ("ang_hombro_der", "dist_tobillo_izq_tobillo_der"),  # brazo der vs apertura de piernas
    ("dist_muneca_izq_muneca_der", "dist_tobillo_izq_tobillo_der"),
    ("ang_hombro_izq", "ang_hombro_der"),                # simetría de brazos
    ("ang_rodilla_izq", "ang_rodilla_der"),              # simetría de piernas
]

N_LANDMARKS = len(config.LANDMARK_NAMES)
N_FRAME_FEATURES = N_LANDMARKS * 2 + len(ANGLES) + len(DISTANCES) + 1        # 37
N_WINDOW_FEATURES = N_FRAME_FEATURES * len(STATS) + len(CORRELATIONS)        # 190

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


def frame_features(landmarks, aspect):
    """
    landmarks: array (12, >=2) con x, y normalizados de MediaPipe (0-1).
    aspect: ancho / alto del fotograma (corrige que x e y estén en escalas distintas).
    Devuelve un vector (37,) o None si el esqueleto es degenerado.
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
    return np.concatenate([norm.ravel(), angles, dists, [hip_y]]).astype(np.float32)


def sequence_frame_features(sequence, aspect):
    """sequence: lista de (12,4) o None. Devuelve (T, 37) con NaN en fotogramas sin persona."""
    out = np.full((len(sequence), N_FRAME_FEATURES), np.nan, dtype=np.float32)
    for t, lm in enumerate(sequence):
        f = frame_features(lm, aspect)
        if f is not None:
            out[t] = f
    return out


def window_features(frame_feats, min_valid_fraction=config.MIN_VALID_FRACTION):
    """
    frame_feats: (T, 37) con NaN en fotogramas inválidos.
    Devuelve el vector (190,) de la ventana o None si hay pocos fotogramas válidos.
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
    return np.concatenate([f.mean(0), f.std(0), f.min(0), f.max(0), vel, corrs]).astype(np.float32)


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
    """Divide la secuencia de un video en ventanas deslizantes -> (N, 190)."""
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
