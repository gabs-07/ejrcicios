"""
Entrenamiento de la MLP.

* Carga los datasets procesados disponibles (1, 2 o 3 ejercicios) y crea un
  único problema de clasificación con 2 clases por ejercicio.
* División: train / val (sacada del split "train" del JSON, por video) / test
  (split "test" del JSON).
* Normalización z-score calculada solo con entrenamiento.
* Pesos por clase para compensar el desbalance.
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
from .mlp_model import MLP, Adam


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, len(y) / (n_classes * np.maximum(counts, 1)), 0.0)
    return w


def _accuracy(model, X, y):
    if len(y) == 0:
        return float("nan")
    return float((model.predict(X) == y).mean())


def plot_history(history, out_dir=config.RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    ep = np.arange(1, len(history["train_loss"]) + 1)
    best = history.get("best_epoch")

    plt.figure(figsize=(8, 5))
    plt.plot(ep, history["train_loss"], label="Entrenamiento")
    plt.plot(ep, history["val_loss"], label="Validación")
    if best:
        plt.axvline(best, color="gray", ls="--", lw=1, label=f"Mejor época ({best})")
    plt.xlabel("Época"); plt.ylabel("Pérdida (entropía cruzada)")
    plt.title("Pérdida durante el entrenamiento"); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir / "loss.png", dpi=120); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(ep, np.array(history["train_acc"]) * 100, label="Entrenamiento")
    plt.plot(ep, np.array(history["val_acc"]) * 100, label="Validación")
    if best:
        plt.axvline(best, color="gray", ls="--", lw=1, label=f"Mejor época ({best})")
    plt.xlabel("Época"); plt.ylabel("Precisión (%)")
    plt.title("Precisión durante el entrenamiento"); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir / "accuracy.png", dpi=120); plt.close()


def train(hidden=None, epochs=config.EPOCHS, lr=config.LEARNING_RATE,
          batch_size=config.BATCH_SIZE, dropout=config.DROPOUT, l2=config.L2_LAMBDA,
          patience=config.EARLY_STOPPING_PATIENCE, seed=config.SEED,
          weights_path=config.WEIGHTS_PATH, run_evaluation=True):
    hidden = hidden or config.HIDDEN_LAYERS
    rng = np.random.default_rng(seed)

    data = load_dataset(seed=seed)
    class_names = data["class_names"]
    Xtr, ytr, _ = data["train"]
    Xva, yva, _ = data["val"]
    if len(ytr) == 0:
        raise RuntimeError("El conjunto de entrenamiento está vacío.")

    mean, std = fit_standardizer(Xtr)
    Xtr_n, Xva_n = standardize(Xtr, mean, std), standardize(Xva, mean, std)

    n_classes = len(class_names)
    cw = class_weights(ytr, n_classes)
    layers = [Xtr.shape[1], *hidden, n_classes]
    model = MLP(layers, dropout=dropout, l2=l2, seed=seed)
    opt = Adam(model, lr=lr)

    print(f"[entrenar] Arquitectura: {' -> '.join(map(str, layers))}  "
          f"(ReLU, dropout={dropout}, L2={l2}, Adam lr={lr}, lote={batch_size})")
    print(f"[entrenar] Clases: {class_names}")
    print(f"[entrenar] Pesos por clase: {np.round(cw, 3).tolist()}")

    history = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best_val, best_epoch, best_params, wait = np.inf, 0, None, 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(ytr))
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            probs, cache = model.forward(Xtr_n[idx], training=True)
            gW, gb = model.backward(probs, cache, ytr[idx], cw[ytr[idx]])
            opt.step(gW, gb)

        p_tr = model.predict_proba(Xtr_n)
        tr_loss = model.loss(p_tr, ytr, cw[ytr])
        tr_acc = float((p_tr.argmax(1) == ytr).mean())
        if len(yva):
            p_va = model.predict_proba(Xva_n)
            va_loss = model.loss(p_va, yva, cw[yva])
            va_acc = float((p_va.argmax(1) == yva).mean())
        else:
            va_loss, va_acc = tr_loss, tr_acc
        history["train_loss"].append(float(tr_loss)); history["val_loss"].append(float(va_loss))
        history["train_acc"].append(tr_acc); history["val_acc"].append(va_acc)

        if epoch == 1 or epoch % 10 == 0:
            print(f"   época {epoch:4d} | pérdida train {tr_loss:.4f} val {va_loss:.4f} | "
                  f"precisión train {tr_acc*100:5.1f}% val {va_acc*100:5.1f}%")

        if va_loss < best_val - 1e-4:
            best_val, best_epoch, wait = va_loss, epoch, 0
            best_params = ([W.copy() for W in model.W], [b.copy() for b in model.b])
        else:
            wait += 1
            if wait >= patience:
                print(f"[entrenar] Parada temprana en la época {epoch} (mejor: {best_epoch})")
                break

    model.W, model.b = best_params
    history["best_epoch"] = best_epoch
    history["seconds"] = round(time.time() - t0, 1)

    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(weights_path, mean=mean, std=std,
               class_names=class_names, exercise_keys=data["exercise_keys"],
               window_size=config.WINDOW_SIZE, sample_fps=config.SAMPLE_FPS,
               n_features=fe.N_WINDOW_FEATURES)

    summary = {
        "arquitectura": layers,
        "clases": class_names,
        "mejor_epoca": best_epoch,
        "precision_train": _accuracy(model, Xtr_n, ytr),
        "precision_val": _accuracy(model, Xva_n, yva),
        "perdida_val_mejor": float(best_val),
        "segundos": history["seconds"],
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"resumen": summary, "historial": history}, f, indent=2, ensure_ascii=False)
    plot_history(history)

    print(f"[entrenar] Modelo guardado en {weights_path}")
    print(f"[entrenar] Precisión final -> train {summary['precision_train']*100:.1f}%  "
          f"val {summary['precision_val']*100:.1f}%   (mejor época {best_epoch}, {history['seconds']} s)")

    if run_evaluation:
        from .evaluate import evaluate
        evaluate(weights_path, data=data)
    return model, history
