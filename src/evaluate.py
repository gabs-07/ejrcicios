"""
Evaluación del modelo guardado.

* Precisión por ventana (lo que ve la red en tiempo real) en val y test.
* Precisión por video (promedio de probabilidades de todas sus ventanas).
* Precisión, exhaustividad (recall) y F1 por clase.
* Matriz de confusión -> results/confusion_matrix.png
* Métricas -> results/metrics.json
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config
from .data_loader import load_dataset
from .mlp_model import ExerciseModel


def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm, class_names):
    out = {}
    for i, c in enumerate(class_names):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                  "f1": round(float(f1), 4), "soporte": int(cm[i, :].sum())}
    return out


def pretty_class(name):
    ex, q = name.split(":")
    return f"{config.EXERCISES[ex]['nombre']}\n{config.QUALITY_TEXT[q]}"


def plot_confusion(cm, class_names, path, title):
    n = len(class_names)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(2.2 * n + 2.5, 2.0 * n + 2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [pretty_class(c) for c in class_names]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]*100:.1f}%)", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=10)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Real"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def _video_level(probs, y, ids):
    yt, yp = [], []
    for vid in np.unique(ids):
        m = ids == vid
        yt.append(int(y[m][0]))
        yp.append(int(probs[m].mean(axis=0).argmax()))
    return np.array(yt), np.array(yp)


def evaluate(weights_path=config.WEIGHTS_PATH, data=None):
    model = ExerciseModel.load(weights_path)
    class_names = model.class_names
    if data is None:
        data = load_dataset(seed=config.SEED, verbose=False)
    if list(data["class_names"]) != class_names:
        raise RuntimeError(
            f"Las clases del modelo {class_names} no coinciden con los datasets "
            f"disponibles {data['class_names']}. Vuelve a entrenar.")
    n = len(class_names)
    results = {"clases": class_names}
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("val", "test"):
        X, y, ids = data[split]
        if len(y) == 0:
            print(f"[evaluar] {split}: sin datos")
            continue
        probs = model.predict_proba(X)
        pred = probs.argmax(axis=1)
        cm = confusion_matrix(y, pred, n)
        vt, vp = _video_level(probs, y, ids)
        vcm = confusion_matrix(vt, vp, n)
        res = {
            "precision_ventanas": round(float((pred == y).mean()), 4),
            "precision_videos": round(float((vt == vp).mean()), 4),
            "n_ventanas": int(len(y)),
            "n_videos": int(len(vt)),
            "por_clase": per_class_metrics(cm, class_names),
            "matriz_confusion_ventanas": cm.tolist(),
            "matriz_confusion_videos": vcm.tolist(),
        }
        # Detalle por tarea: ¿acierta el ejercicio? y, dentro de cada ejercicio, ¿BIEN/MAL?
        res["precision_ejercicio"] = round(float((pred // 2 == y // 2).mean()), 4)
        res["precision_calidad_por_ejercicio"] = {}
        for i, e in enumerate(model.exercise_keys):
            m = (y // 2) == i
            if m.any():
                pq = probs[m, 2 * i:2 * i + 2].argmax(axis=1)
                vt_e = [(probs[m][ids[m] == u, 2 * i:2 * i + 2].mean(0).argmax() == y[m][ids[m] == u][0] % 2)
                        for u in np.unique(ids[m])]
                res["precision_calidad_por_ejercicio"][e] = {
                    "ventanas": round(float((pq == y[m] % 2).mean()), 4),
                    "videos": round(float(np.mean(vt_e)), 4)}
        results[split] = res
        name = "Validación" if split == "val" else "Prueba"
        print(f"\n[evaluar] {name}: precisión por ventana {res['precision_ventanas']*100:.2f}% "
              f"({len(y)} ventanas) | por video {res['precision_videos']*100:.2f}% ({len(vt)} videos)")
        print(f"   {'clase':28s} {'precisión':>9s} {'recall':>7s} {'F1':>6s} {'n':>6s}")
        for c, m in res["por_clase"].items():
            print(f"   {c:28s} {m['precision']*100:8.1f}% {m['recall']*100:6.1f}% "
                  f"{m['f1']:6.3f} {m['soporte']:6d}")
        print(f"   -> reconoce el ejercicio: {res['precision_ejercicio']*100:.1f}% de las ventanas")
        for e, r in res["precision_calidad_por_ejercicio"].items():
            print(f"   -> BIEN/MAL en {config.EXERCISES[e]['nombre']:18s}: "
                  f"{r['ventanas']*100:5.1f}% por ventana | {r['videos']*100:5.1f}% por video")
        if split == "test":
            plot_confusion(cm, class_names, config.RESULTS_DIR / "confusion_matrix.png",
                           "Matriz de confusión (prueba, por ventana)")
            plot_confusion(vcm, class_names, config.RESULTS_DIR / "confusion_matrix_videos.png",
                           "Matriz de confusión (prueba, por video)")

    # Guarda en el modelo qué tan confiable es el BIEN/MAL de cada ejercicio
    # (precisión por video en prueba); la cámara lo usa para avisar al usuario.
    if "test" in results:
        model.meta["precision_calidad_test"] = {
            e: r["videos"] for e, r in results["test"]["precision_calidad_por_ejercicio"].items()}
        model.save(weights_path)

    with open(config.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[evaluar] Gráficas y métricas guardadas en {config.RESULTS_DIR}")
    return results
