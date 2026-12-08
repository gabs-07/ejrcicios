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
          ──> ventanas deslizantes de 45 fotogramas (3 s)
          ──> vector de 265 características ──> MLPs
```

Articulaciones: hombros (11, 12), codos (13, 14), muñecas (15, 16),
caderas (23, 24), rodillas (25, 26), tobillos (27, 28).

## 3. Características de entrada (265 por ventana)

**Por fotograma (52):**
* 24 coordenadas (x, y) centradas en el punto medio de las caderas y divididas
  por la longitud del torso → no importa dónde esté la persona ni a qué distancia.
* 8 ángulos 2D: codos, hombros, caderas y rodillas, izq. y der.
* 4 distancias normalizadas: muñecas, codos, rodillas, tobillos.
* 1 altura de cadera (rebote del salto).
* 15 medidas 3D (usan también la profundidad z): 8 ángulos y 4 distancias en 3D,
  inclinación del tronco, separación rodillas/tobillos y altura de las muñecas.
  Cambian menos con el ángulo de la cámara.

**Por ventana de 3 s:** percentiles 10/50/90, desviación y velocidad media de cada
una de las 52 (260) + 5 correlaciones de coordinación (brazos vs piernas,
izquierda vs derecha).

Cada MLP de calidad usa el subconjunto que mejor le funciona
(`"caracteristicas"` en `config.EXERCISES`):

| Subconjunto | Qué incluye | Se usa en |
|---|---|---|
| `2d` | todo menos 3D (190) | saltos de tijera (videos de frente; la z de MediaPipe es ruidosa) |
| `invariante` | ángulos, distancias, 3D, correlaciones; sin coordenadas x/y (145) | ejercicios propios grabados desde varios ángulos |
| `3d` / `todo` | solo 3D (75) / las 265 | opcionales |

Aumentación: cada video de entrenamiento se duplica en espejo (izquierda ↔ derecha).

## 4. Arquitectura neuronal (modelo jerárquico)

```
                ┌─> MLP de EJERCICIO  265 → 64 (ReLU) → E (Softmax)   ¿qué ejercicio es?
ventana (265) ──┤
                └─> MLP de CALIDAD por ejercicio  n → 64 (ReLU) → 2   ¿BIEN o MAL?

P(ejercicio e, calidad q) = P(e) · P(q | e)
```

Separar las tareas ayuda: reconocer el ejercicio es fácil y usa todas las
características; cada red de calidad se especializa en su ejercicio.
Todas son la MLP de `src/mlp_model.py` (NumPy, inicialización He, ReLU,
dropout 0.3, entropía cruzada con pesos por clase + L2 1e-3, Adam lr 1e-3,
lotes de 64, mínimo 20 épocas y parada temprana con paciencia 15).

* Normalización z-score calculada solo con entrenamiento.
* División: **test** = split `test` del JSON; **validación** = 15 % de los videos
  de `train` (por video, para que un mismo video no quede en dos conjuntos).
* Todo se guarda en `models/mlp_weights.npz`, incluida la precisión de prueba de
  cada ejercicio, que la cámara usa para avisar si un veredicto es poco confiable.

## 5. Integración de los ejercicios

* `config.EXERCISE_SLOTS` asigna `ejercicio_1/2/3` a los ejercicios del JSON;
  los propios (`python main.py agregar ...`) toman `ejercicio_4`, `ejercicio_5`, ...
* Al entrenar se cargan **todos** los `ejercicio_N.json` que existan.
* En la cámara:
  * **Esperando movimiento**: si estás quieto (umbral aprendido de los datos).
  * **Ejercicio no reconocido**: si la MLP de ejercicio tiene < 60 % de confianza.
  * **BIEN / MAL HECHO** con su confianza; en amarillo y "poco confiable" si ese
    ejercicio acertó menos del 70 % en prueba.

## 6. Resultados actuales (prueba)

Ejercicios: saltos de tijera, sentadilla y lagartija (videos del dataset QEVD).
La prueba usa el split `test` del JSON: personas distintas a las de entrenamiento.

| Tarea | Por ventana | Por video |
|---|---|---|
| Reconocer el ejercicio | 99.1 % | — |
| BIEN/MAL saltos de tijera | 89.9 % | **94.2 %** |
| BIEN/MAL sentadilla | 74.6 % | **77.3 %** |
| BIEN/MAL lagartija | 68.9 % | **71.5 %** |

**Qué detecta bien y qué no** (prueba, por video):
* Sentadilla: poca profundidad / insuficiente (82–100 %), espalda no recta (77 %),
  sentadillas correctas (87 %). Falla con "rodillas por delante de los pies" (38 %):
  ese error ocurre en profundidad y de frente no se ve.
* Lagartija: poca profundidad, insuficiente y cabeza abajo (100 %), cadera elevada
  (88 %). Falla más con cadera hundida (59 %) y con las correctas (~60 %): con la
  cámara en el piso de frente las piernas casi no se ven (visibilidad de tobillos
  0.13), así que la línea del cuerpo se estima mal.

**Variantes probadas sin mejora en prueba** (mismas personas nunca en entrenamiento
y prueba): características `invariante`/`todo`, ignorar piernas en lagartija,
redes de 32 a 128+64 neuronas, más dropout/L2, ventanas de 2–4 s y ensambles de
5 MLPs. Algunas mejoraban 1–3 puntos en validación cruzada, pero esa validación
mezcla videos de la misma persona y resulta optimista. Para subir más hacen falta
más videos de personas distintas (el JSON tiene ~4 100 sentadillas y ~5 700
lagartijas etiquetadas) o grabaciones laterales para los errores de profundidad.

## 7. Agregar ejercicios propios

1. Organiza los videos en `bien/` y `mal/` (o `good/` y `bad/`; pueden tener
   subcarpetas, p. ej. `front/`, `side/`).
2. `python main.py agregar --ejercicio curl_biceps --nombre "Curl de biceps" --carpeta ~/Downloads/curl`
3. `python main.py extraer --ejercicio curl_biceps`
4. `python main.py entrenar`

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
* El veredicto aparece después de ~3 s de movimiento (lo que dura una ventana).
* Si el resultado fluctúa, sube `EMA_ALPHA` en `config.py`; si tarda en reaccionar, bájalo.
* Si la validación queda muy por debajo del entrenamiento (sobreajuste), prueba
  redes de calidad más chicas o más regularizadas: `--ocultas 32 --dropout 0.4 --l2 0.01`.
