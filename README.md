# Detector de ejercicios físicos con una MLP desde cero

Sistema que usa la cámara web para reconocer un ejercicio y decir si se está
haciendo **BIEN HECHO** o **MAL HECHO**, con su porcentaje de confianza.

* **MediaPipe Pose** se usa solo para obtener las coordenadas de las articulaciones.
* **La clasificación la hace una red MLP escrita desde cero en NumPy**
  (pesos aleatorios, forward, retropropagación y Adam implementados a mano).
  No se usan modelos preentrenados, TensorFlow, PyTorch ni la MLP de scikit-learn.

---

## 1. Análisis del JSON proporcionado (`datos_limpios.json`)

El archivo **no contiene coordenadas**. Es una lista de 14 983 objetos, uno por
video, con esta estructura real:

```json
{
  "video_path": "./00228434.mp4",
  "labels": ["jumping jacks - speed=0.50 rps", "jumping jacks - arms_rom=3.0", "jumping jacks - legs_rom=3.0"],
  "labels_descriptive": ["jumping jacks - speed=0.50 rps", "..."],
  "split": "train",
  "ejercicio": "saltos_tijera"
}
```

| ejercicio      | videos | variantes principales                                      |
|----------------|-------:|------------------------------------------------------------|
| lagartija      | 5 731  | pushups, spider man pushup, yoga pushup, pushups on knees… |
| zancada        | 4 573  | alternating forward lunges, lateral lunge…                 |
| sentadilla     | 4 141  | squats, squat jump, jumping lunges…                        |
| saltos_tijera  |   538  | jumping jacks                                              |

* `split` ya separa **train** (12 602) y **test** (2 381).
* Las etiquetas son de dos tipos:
  * **Errores** con texto: `not jumping`, `opposite` (brazos y piernas desfasados),
    `puppet dance`, `not synchronized`, `knees over toes`, `elevated hips`…
  * **Valores numéricos** `clave=valor`: `arms_rom`, `legs_rom`, `rom`, `speed`, `depth`…
* El ZIP `saltos_tijera.zip` trae exactamente los **538 videos** de saltos de tijera
  referenciados en el JSON (≈5 s, 30 fps, 640×360 o 640×480).

### Conversión a BIEN HECHO / MAL HECHO

El JSON no trae la etiqueta binaria, así que se deriva con reglas configurables
(`src/config.py → EXERCISES`). Para **saltos de tijera**:

| Resultado  | Condición |
|------------|-----------|
| MAL HECHO  | `not jumping`, `opposite`, `puppet dance`, `not synchronized`, o `arms_rom ≤ 2`, o `legs_rom ≤ 1` |
| BIEN HECHO | sin errores y `arms_rom ≥ 3` y `legs_rom ≥ 2` |
| Descartado | ambiguos (solo `single repetition`, solo `early stopping`, etc.) |

Resultado: train 86 BIEN / 152 MAL, test 92 BIEN / 114 MAL, 94 descartados.

> **Supuesto a verificar:** que un `*_rom` más alto signifique mayor amplitud.
> Después de extraer los landmarks, `python main.py analizar --rom` lo comprueba
> con los datos reales (el rango del ángulo de hombros debe crecer con `arms_rom`).
> Si no fuera así, cambia los umbrales en `config.py`.

Para sentadilla, lagartija y zancada ya hay reglas iniciales (`no obvious issue`
/ `good form` = BIEN, lista de errores = MAL). Revísalas antes de entrenar con ellos.

## 2. Procesamiento de los datos

```
video .mp4 ──OpenCV──> fotogramas (muestreo a 15 fps)
          ──MediaPipe Pose──> 33 landmarks ──> 12 articulaciones (x, y, z, visibilidad)
          ──> datasets/ejercicio_N.json  (coordenadas crudas + BIEN/MAL + split)
          ──> ventanas deslizantes de 30 fotogramas (2 s), paso 5
          ──> vector de 190 características ──> MLP
```

Articulaciones: hombros (11, 12), codos (13, 14), muñecas (15, 16),
caderas (23, 24), rodillas (25, 26), tobillos (27, 28).

## 3. Características de entrada de la MLP (190)

**Por fotograma (37):**
* 24 coordenadas (x, y) centradas en el punto medio de las caderas y divididas
  por la longitud del torso → no importa dónde esté la persona ni a qué distancia.
* 8 ángulos: codos, hombros (apertura del brazo), caderas y rodillas, izq. y der.
* 4 distancias normalizadas: muñecas, codos, rodillas, tobillos.
* 1 altura de cadera (para medir el rebote del salto).

**Por ventana de 2 s (190):** media, desviación, mínimo, máximo y velocidad media
de cada una de las 37 (185) + 5 correlaciones de coordinación (brazo vs apertura de
piernas, izquierda vs derecha). Las correlaciones permiten detectar errores
como `opposite`, que las estadísticas por separado no distinguen.

Como la MLP no tiene memoria, resumir la ventana así le da información del
**movimiento** y no solo de una postura congelada.

Aumentación: cada video de entrenamiento se duplica en espejo (izquierda ↔ derecha),
lo que además hace al modelo robusto al efecto espejo de la cámara web.

## 4. Arquitectura neuronal

```
Entrada 190 ─> Densa 128 + ReLU + Dropout 0.3
           ─> Densa 64  + ReLU + Dropout 0.3
           ─> Densa 2·E + Softmax          (E = número de ejercicios cargados)
```

* Inicialización He aleatoria; sesgos en cero.
* Pérdida: entropía cruzada categórica con pesos por clase + L2 (1e-4).
* Optimizador Adam (lr 1e-3), mini-lotes de 64, hasta 200 épocas,
  parada temprana (paciencia 25) restaurando la mejor época.
* Normalización z-score calculada solo con entrenamiento y guardada con el modelo.
* División: **test** = split `test` del JSON; **validación** = 15 % de los videos
  de `train` (estratificado y **por video**, para que ventanas de un mismo video
  no queden en dos conjuntos).

Todo está en `src/mlp_model.py` (~170 líneas de NumPy).

## 5. Integración de los tres ejercicios

Es **un único modelo** con 2 clases por ejercicio:

```
saltos_tijera:BIEN, saltos_tijera:MAL, sentadilla:BIEN, sentadilla:MAL, lagartija:BIEN, lagartija:MAL
```

* `config.EXERCISE_SLOTS` asigna `ejercicio_1/2/3` a cada ejercicio.
* `python main.py extraer --ejercicio sentadilla` genera `datasets/ejercicio_2.json`.
* Al entrenar se cargan **todos** los `ejercicio_N.json` que existan; la capa de
  salida crece sola (2 → 4 → 6 neuronas).
* En tiempo real: ejercicio = el que suma más probabilidad (BIEN + MAL);
  calidad = la más probable dentro de ese ejercicio.

El JSON incluye un 4º ejercicio (zancada). Para usarlo en lugar de otro, cambia
su nombre en `EXERCISE_SLOTS`.

> Con un solo ejercicio cargado, la red solo decide BIEN/MAL y el nombre del
> ejercicio será siempre "Saltos de tijera". El reconocimiento del ejercicio
> empieza a funcionar al agregar el segundo dataset.

---

## Instalación

Python 3.9–3.12 (las versiones que soporta MediaPipe).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

La primera vez que se use MediaPipe se descargará `models/pose_landmarker_full.task`
(modelo oficial de landmarks de Google, ~9 MB). Si tu red lo bloquea, descárgalo
manualmente desde la URL que aparece en `src/config.py`.

## Uso paso a paso

1. Descomprime `saltos_tijera.zip` dentro de `datasets/videos/`
   (debe quedar `datasets/videos/saltos_tijera/*.mp4`).
2. Revisa el dataset:
   ```bash
   python main.py analizar
   ```
3. Extrae los landmarks (≈5–15 min con 538 videos; se puede interrumpir y reanudar):
   ```bash
   python main.py extraer --ejercicio saltos_tijera
   ```
   Prueba rápida: `--limite 20`.
4. Verifica la interpretación de `arms_rom` / `legs_rom`:
   ```bash
   python main.py analizar --rom
   ```
5. Entrena (genera gráficas, métricas y pesos):
   ```bash
   python main.py entrenar
   ```
6. Usa la cámara:
   ```bash
   python main.py camara
   python main.py camara --fuente 1                       # otra cámara
   python main.py camara --fuente datasets/videos/saltos_tijera/00228434.mp4
   ```
   Teclas: `q` salir · `r` reiniciar análisis · `m` espejo.

Para agregar los otros ejercicios: copia sus videos en `datasets/videos/<ejercicio>/`,
ejecuta `python main.py extraer --ejercicio sentadilla` (y `lagartija`) y vuelve a
entrenar.

## Salidas

| Archivo | Contenido |
|---|---|
| `models/mlp_weights.npz` | pesos, sesgos, normalización y nombres de clase |
| `results/loss.png` | pérdida de entrenamiento y validación por época |
| `results/accuracy.png` | precisión de entrenamiento y validación por época |
| `results/confusion_matrix.png` | matriz de confusión en prueba (por ventana) |
| `results/confusion_matrix_videos.png` | matriz de confusión en prueba (por video) |
| `results/metrics.json` | precisión, recall y F1 por clase (val y test) |
| `results/training_history.json` | historial completo y resumen |

## Estructura

```
exercise_detector/
├── datasets/
│   ├── etiquetas/datos_limpios.json   # JSON original
│   ├── videos/saltos_tijera/*.mp4      # videos (no incluidos)
│   ├── ejercicio_1.json                # generado: landmarks de saltos de tijera
│   ├── ejercicio_2.json                # generado: 2º ejercicio
│   └── ejercicio_3.json                # generado: 3º ejercicio
├── models/mlp_weights.npz
├── results/
├── src/
│   ├── config.py            # rutas, reglas BIEN/MAL, hiperparámetros
│   ├── data_loader.py       # etiquetas, ventanas, particiones, normalización
│   ├── pose_detector.py     # MediaPipe (solo landmarks) + dibujo del esqueleto
│   ├── feature_extractor.py # ángulos, distancias, coordenadas, ventana
│   ├── build_dataset.py     # videos -> ejercicio_N.json
│   ├── mlp_model.py         # MLP + Adam desde cero
│   ├── train.py             # entrenamiento y gráficas
│   ├── evaluate.py          # métricas y matriz de confusión
│   └── camera.py            # tiempo real
├── requirements.txt
└── main.py
```

## Consejos

* Colócate de frente a la cámara con el cuerpo completo visible (de tobillos a manos).
* El veredicto aparece después de ~2 s de movimiento (lo que dura una ventana).
* Si el resultado fluctúa, sube `EMA_ALPHA` en `config.py`; si tarda en reaccionar, bájalo.
* Con pocos videos (238 de entrenamiento) es normal cierto sobreajuste; prueba
  `--ocultas 64 32` o `--dropout 0.4` si la validación queda muy por debajo del entrenamiento.
