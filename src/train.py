"""
Entrenamiento del modelo jerárquico (todas las redes son la MLP propia en NumPy).

  1. MLP de EJERCICIO: reconoce cuál ejercicio se está haciendo
     (solo si hay 2 o más ejercicios cargados).
  2. MLP de CALIDAD, una por ejercicio: decide BIEN / MAL usando solo
     los datos de ese ejercicio. Separar las tareas ayuda porque cada red
     de calidad se concentra en los detalles finos de su ejercicio.

* División: train / val (sacada del split "train" del JSON, por video) / test.
* Normalización z-score con los datos de entrenamiento.
* Pesos por clase para compensar desbalance.
* Mini-lotes + Adam + parada temprana sobre la pérdida de validación.
* Genera results/loss.png, results/accuracy.png, results/training_history.json
  y guarda models/mlp_weights.npz.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config
from . import feature_extractor as fe
from .data_loader import fit_standardizer, load_dataset, standardize
from .mlp_model import MLP, Adam, ExerciseModel


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    return np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)


def fit_mlp(name, Xtr, ytr, Xva, yva, n_classes, hidden, dropout, l2, lr,
            batch_size, epochs, patience, seed, min_epochs=config.MIN_EPOCHS):
    """Entrena una MLP con parada temprana. Devuelve (modelo, historial)."""
    rng = np.random.default_rng(seed)
    cw = class_weights(ytr, n_classes)
    model = MLP([Xtr.shape[1], *hidden, n_classes], dropout=dropout, l2=l2, seed=seed)
    opt = Adam(model, lr=lr)
    print(f"\n[entrenar] {name}: {' -> '.join(map(str, model.layer_sizes))}  "
          f"(ReLU, dropout={dropout}, L2={l2}, {len(ytr)} ventanas train / {len(yva)} val)")

    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best, best_ep, best_params, wait = np.inf, 0, None, 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(ytr))
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            probs, cache = model.forward(Xtr[idx], training=True)
            gW, gb = model.backward(probs, cache, ytr[idx], cw[ytr[idx]])
            opt.step(gW, gb)
        p_tr = model.predict_proba(Xtr)
        tr_loss, tr_acc = model.loss(p_tr, ytr, cw[ytr]), float((p_tr.argmax(1) == ytr).mean())
        if len(yva):
            p_va = model.predict_proba(Xva)
            va_loss, va_acc = model.loss(p_va, yva, cw[yva]), float((p_va.argmax(1) == yva).mean())
        else:
            va_loss, va_acc = tr_loss, tr_acc
        hist["train_loss"].append(float(tr_loss)); hist["val_loss"].append(float(va_loss))
        hist["train_acc"].append(tr_acc); hist["val_acc"].append(va_acc)
        if ep == 1 or ep % 10 == 0:
            print(f"   época {ep:4d} | pérdida train {tr_loss:.4f} val {va_loss:.4f} | "
                  f"precisión train {tr_acc*100:5.1f}% val {va_acc*100:5.1f}%")
        if ep < min_epochs:
            continue
        if va_loss < best - 1e-4:
            best, best_ep, wait = va_loss, ep, 0
            best_params = ([W.copy() for W in model.W], [b.copy() for b in model.b])
        else:
            wait += 1
            if wait >= patience:
                print(f"   parada temprana en la época {ep} (mejor: {best_ep})")
                break
    if best_params is None:  # menos épocas que min_epochs: se queda la última
        best_ep = len(hist["val_loss"])
        best_params = (model.W, model.b)
    model.W, model.b = best_params
    hist["best_epoch"] = best_ep
    print(f"   mejor época {best_ep}: precisión val {hist['val_acc'][best_ep-1]*100:.1f}%")
    return model, hist


def plot_history(histories, out_dir=config.RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for metric, ylabel, fname, scale in (("loss", "Pérdida (entropía cruzada)", "loss.png", 1),
                                         ("acc", "Precisión (%)", "accuracy.png", 100)):
        plt.figure(figsize=(9, 5.5))
        for i, (name, h) in enumerate(histories.items()):
            c = colors[i % len(colors)]
            ep = np.arange(1, len(h[f"train_{metric}"]) + 1)
            plt.plot(ep, np.array(h[f"train_{metric}"]) * scale, color=c, ls="--", lw=1)
            plt.plot(ep, np.array(h[f"val_{metric}"]) * scale, color=c, lw=2, label=name)
            plt.axvline(h["best_epoch"], color=c, ls=":", lw=1)
        plt.xlabel("Época"); plt.ylabel(ylabel)
        plt.title(f"{ylabel.split(' (')[0]} por red  (línea continua = validación, "
                  "discontinua = entrenamiento)", fontsize=10)
        plt.grid(alpha=0.3); plt.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(out_dir / fname, dpi=120); plt.close()


def train(hidden=None, epochs=config.EPOCHS, lr=config.LEARNING_RATE,
          batch_size=config.BATCH_SIZE, dropout=config.DROPOUT, l2=config.L2_LAMBDA,
          patience=config.EARLY_STOPPING_PATIENCE, seed=config.SEED,
          weights_path=config.WEIGHTS_PATH, run_evaluation=True):
    hidden = hidden or config.HIDDEN_LAYERS
    data = load_dataset(seed=seed)
    keys = data["exercise_keys"]
    Xtr, ytr, _ = data["train"]
    Xva, yva, _ = data["val"]
    if len(ytr) == 0:
        raise RuntimeError("El conjunto de entrenamiento está vacío.")

    mean, std = fit_standardizer(Xtr)
    Xtr_n, Xva_n = standardize(Xtr, mean, std), standardize(Xva, mean, std)
    t0 = time.time()
    histories = {}

    # 1) MLP de ejercicio (clase // 2 = índice del ejercicio)
    ex_mlp = None
    if len(keys) > 1:
        ex_mlp, histories["Ejercicio"] = fit_mlp(
            "MLP de ejercicio", Xtr_n, ytr // 2, Xva_n, yva // 2, len(keys),
            config.EXERCISE_HIDDEN, config.EXERCISE_DROPOUT, config.EXERCISE_L2, lr,
            batch_size, epochs, patience, seed)

    # 2) MLP de calidad por ejercicio (clase % 2: 0 = BIEN, 1 = MAL)
    quality, quality_cols = {}, {}
    for i, e in enumerate(keys):
        mtr, mva = (ytr // 2) == i, (yva // 2) == i
        kind = config.EXERCISES[e].get("caracteristicas", "2d")
        c = quality_cols[e] = fe.feature_subset(kind)
        name = f"Calidad {config.EXERCISES[e]['nombre']}"
        print(f"\n[entrenar] {name}: características '{kind}' ({len(c)})", end="")
        quality[e], histories[name] = fit_mlp(
            name, Xtr_n[mtr][:, c], ytr[mtr] % 2, Xva_n[mva][:, c], yva[mva] % 2, 2,
            hidden, dropout, l2, lr, batch_size, epochs, patience, seed + i + 1)

    # Umbral de movimiento: por debajo, la cámara muestra "esperando movimiento".
    # Columna de velocidad de los 8 ángulos 2D dentro del vector de ventana.
    names = fe.window_feature_names()
    cols = [names.index(f"vel_ang_{v}") for _, v, _ in fe.ANGLES]
    motion = Xtr[:, cols].mean(axis=1) * 180.0
    motion_thr = float(config.MOTION_THRESHOLD_FACTOR * np.percentile(motion, 5))

    model = ExerciseModel(keys, mean, std, ex_mlp, quality, quality_cols, meta={
        "window_size": config.WINDOW_SIZE, "sample_fps": config.SAMPLE_FPS,
        "n_features": fe.N_WINDOW_FEATURES, "motion_threshold": motion_thr})
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(weights_path)

    acc_tr = float((model.predict(Xtr) == ytr).mean())
    acc_va = float((model.predict(Xva) == yva).mean()) if len(yva) else float("nan")
    summary = {"clases": model.class_names, "precision_train": acc_tr, "precision_val": acc_va,
               "umbral_movimiento_grados_por_fotograma": motion_thr,
               "mejor_epoca_por_red": {k: h["best_epoch"] for k, h in histories.items()},
               "segundos": round(time.time() - t0, 1)}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"resumen": summary, "historial": histories}, f, indent=2, ensure_ascii=False)
    plot_history(histories)

    print(f"\n[entrenar] Modelo guardado en {weights_path}")
    print(f"[entrenar] Precisión combinada -> train {acc_tr*100:.1f}%  val {acc_va*100:.1f}%  "
          f"({summary['segundos']} s)")

    if run_evaluation:
        from .evaluate import evaluate
        evaluate(weights_path, data=data)
    return model, histories
