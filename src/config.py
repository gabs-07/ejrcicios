"""
Configuración central del proyecto.

Todo lo que depende del dataset (rutas, ejercicios, reglas BIEN/MAL,
hiperparámetros) vive aquí para que el resto del código sea genérico.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"
LABELS_JSON = DATASETS_DIR / "etiquetas" / "datos_limpios.json"   # JSON original de etiquetas
VIDEOS_DIR = DATASETS_DIR / "videos"                               # videos .mp4 (una subcarpeta por ejercicio)
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
WEIGHTS_PATH = MODELS_DIR / "mlp_weights.npz"

# ---------------------------------------------------------------------------
# MediaPipe Pose (solo extracción de landmarks, NUNCA clasificación)
# ---------------------------------------------------------------------------
POSE_MODEL_VARIANT = "full"  # "lite" | "full" | "heavy"
POSE_MODEL_PATH = MODELS_DIR / f"pose_landmarker_{POSE_MODEL_VARIANT}.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    f"pose_landmarker_{POSE_MODEL_VARIANT}/float16/latest/"
    f"pose_landmarker_{POSE_MODEL_VARIANT}.task"
)
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# 12 articulaciones usadas (índices oficiales de MediaPipe Pose, 33 puntos)
LANDMARKS = {
    "hombro_izq": 11, "hombro_der": 12,
    "codo_izq": 13, "codo_der": 14,
    "muneca_izq": 15, "muneca_der": 16,
    "cadera_izq": 23, "cadera_der": 24,
    "rodilla_izq": 25, "rodilla_der": 26,
    "tobillo_izq": 27, "tobillo_der": 28,
}
LANDMARK_NAMES = list(LANDMARKS.keys())
LANDMARK_IDS = list(LANDMARKS.values())

# ---------------------------------------------------------------------------
# Muestreo temporal y ventanas
# ---------------------------------------------------------------------------
SAMPLE_FPS = 15          # fotogramas por segundo que se analizan (videos y cámara)
WINDOW_SIZE = 45         # fotogramas por ventana  -> 3 s a 15 fps
WINDOW_STRIDE = 10       # desplazamiento entre ventanas al crear el dataset
MIN_VALID_FRACTION = 0.7 # % mínimo de fotogramas con persona detectada en una ventana

# ---------------------------------------------------------------------------
# Ejercicios
#   EXERCISE_SLOTS : archivo procesado -> clave del ejercicio
#   EXERCISES      : nombre visible y regla para convertir las etiquetas
#                    originales del JSON en BIEN HECHO / MAL HECHO.
#
# "caracteristicas" (opcional): qué usa su MLP de calidad -> "2d" (por defecto),
#   "invariante" (sin coordenadas x/y, con 3D; mejor si hay videos desde varios
#   ángulos), "3d" o "todo".
#
# Regla (se aplica en este orden sobre el texto después de " - "):
#   1. si alguna etiqueta está en "mal"                     -> MAL
#   2. si algún valor numérico clave=v cumple v <= umbral    -> MAL   (umbrales_mal)
#   3. si alguna etiqueta está en "bien"                    -> BIEN
#   4. si TODOS los umbrales_bien existen y v >= umbral      -> BIEN
#   5. en otro caso                                          -> se descarta (ambiguo)
# ---------------------------------------------------------------------------
EXERCISE_SLOTS = {
    "ejercicio_1": "saltos_tijera",
    "ejercicio_2": "sentadilla",   # cámbialo a "zancada" si ese es tu 2º/3º ejercicio
    "ejercicio_3": "lagartija",
}

EXERCISES = {
    "saltos_tijera": {
        "nombre": "Saltos de tijera",
        "caracteristicas": "2d",
        "mal": ["not jumping", "opposite", "puppet dance", "not synchronized"],
        "umbrales_mal": {"arms_rom": 2.0, "legs_rom": 1.0},
        "bien": [],
        "umbrales_bien": {"arms_rom": 3.0, "legs_rom": 2.0},
    },
    "sentadilla": {
        "nombre": "Sentadilla",
        "caracteristicas": "2d",
        "mal": ["shallow", "shallow squat", "shallow squat no jump", "no squat", "no jump",
                "knees over toes", "knee over toes", "knees inwards", "inward knees",
                "back not straight", "leaning forward", "insufficient", "losing balance",
                "lazy", "knees touching ground", "not alternating legs",
                "no arms", "one arm", "low arm range of motion"],
        "umbrales_mal": {},
        "bien": ["no obvious issue"],
        "umbrales_bien": {},
    },
    "lagartija": {
        "nombre": "Lagartija",
        "caracteristicas": "2d",
        "mal": ["elevated hips", "high hips", "hips too low", "hips too high",
                "hips too high during pushup phase", "butt sinking", "rounded back",
                "shallow", "shallow pushup", "no pushup", "child pose cheat", "sloppy",
                "insufficient", "too shallow downward dog", "sitting down", "bent knees",
                "not finishing the pushup, going straight to downward dog",
                "not synchronized (down, up, leg)", "not synchronized (down, leg, up)",
                "not synchronized (down, leg in, up, leg out)", "not bringing leg far enough"],
        "umbrales_mal": {"rom": 2.0},
        "bien": ["good form"],
        "umbrales_bien": {"rom": 4.0},
    },
    "zancada": {
        "nombre": "Zancada",
        "caracteristicas": "2d",
        "mal": ["not bending back leg", "leaning forward", "upper body leaning forward",
                "losing balance", "bending knee too far forward",
                "front knee going forward over toes", "knee over toe", "knee over toes",
                "too shallow", "insufficient", "torso bent sideways", "torso bent forward",
                "heel off the floor", "wrong knee bent", "no stepping",
                "not bending left knee", "not bending right knee", "shallow and low"],
        "umbrales_mal": {"rom": 1.0},
        "bien": ["no obvious issue"],
        "umbrales_bien": {},
    },
}

QUALITY_LABELS = ("BIEN", "MAL")
QUALITY_TEXT = {"BIEN": "BIEN HECHO", "MAL": "MAL HECHO"}

# ---------------------------------------------------------------------------
# Red neuronal MLP
# ---------------------------------------------------------------------------
SEED = 42
VAL_FRACTION = 0.15      # parte del split "train" del JSON reservada para validación

# MLP de calidad (una por ejercicio, decide BIEN / MAL)
HIDDEN_LAYERS = [64]
DROPOUT = 0.3
L2_LAMBDA = 1e-3

# MLP de ejercicio (decide cuál ejercicio es; tarea más fácil)
EXERCISE_HIDDEN = [64]
EXERCISE_DROPOUT = 0.3
EXERCISE_L2 = 1e-3

LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 150
EARLY_STOPPING_PATIENCE = 15
MIN_EPOCHS = 20          # la parada temprana no puede elegir una época anterior a esta
FLIP_AUGMENTATION = True # duplica el entrenamiento con espejo horizontal (izq <-> der)

# ---------------------------------------------------------------------------
# Tiempo real
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
PREDICT_EVERY = 3        # predecir cada N fotogramas muestreados
EMA_ALPHA = 0.5          # suavizado exponencial de probabilidades (0 = sin suavizar)
CONFIDENCE_THRESHOLD = 0.60      # por debajo, el veredicto se muestra en amarillo
EXERCISE_CONFIDENCE_THRESHOLD = 0.60  # por debajo: "Ejercicio no reconocido"
RELIABLE_QUALITY_ACCURACY = 0.70 # si el BIEN/MAL de un ejercicio acertó menos en prueba -> "poco confiable"
MOTION_THRESHOLD_FACTOR = 0.5    # umbral de "quieto" = factor x percentil 5 del movimiento en entrenamiento

# ---------------------------------------------------------------------------
# Ejercicios propios (agregados con:  python main.py agregar ...)
#   Se registran en datasets/etiquetas/ejercicios_propios.json y se cargan
#   aquí automáticamente: no hace falta editar este archivo.
# ---------------------------------------------------------------------------
CUSTOM_EXERCISES_JSON = DATASETS_DIR / "etiquetas" / "ejercicios_propios.json"
CUSTOM_LABELS_JSON = DATASETS_DIR / "etiquetas" / "etiquetas_propias.json"


def _load_custom_exercises():
    import json
    if not CUSTOM_EXERCISES_JSON.exists():
        return
    with open(CUSTOM_EXERCISES_JSON, encoding="utf-8") as f:
        custom = json.load(f)
    for key, info in custom.items():
        EXERCISES[key] = {"nombre": info["nombre"], "mal": ["mal"], "umbrales_mal": {},
                          "bien": ["bien"], "umbrales_bien": {},
                          "caracteristicas": info.get("caracteristicas", "invariante")}
        EXERCISE_SLOTS[info["slot"]] = key


_load_custom_exercises()
