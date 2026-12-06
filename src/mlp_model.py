"""
Perceptrón multicapa (MLP) implementado desde cero con NumPy.

  entrada (265) -> [Densa + ReLU + Dropout] x k -> Densa -> Softmax

* Inicialización aleatoria He (pesos ~ N(0, 2/fan_in)), sesgos en cero.
* Pérdida: entropía cruzada categórica (con pesos por clase opcionales)
  + regularización L2.
* Retropropagación escrita a mano.
* Optimizador Adam escrito a mano.
* Guardado / carga de pesos y sesgos en .npz (junto con la normalización
  y los nombres de clase, para poder usar el modelo sin reentrenar).
"""
import json

import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0).astype(z.dtype)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


class MLP:
    def __init__(self, layer_sizes, dropout=0.0, l2=0.0, seed=None):
        """
        layer_sizes: [n_entrada, oculta_1, ..., oculta_k, n_clases]
        """
        if len(layer_sizes) < 3:
            raise ValueError("Se necesita al menos una capa oculta")
        self.layer_sizes = list(layer_sizes)
        self.dropout = float(dropout)
        self.l2 = float(l2)
        self.rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))

    @property
    def n_classes(self):
        return self.layer_sizes[-1]

    # ------------------------------------------------------------------ forward
    def forward(self, X, training=False):
        """Devuelve (probabilidades, caché para la retropropagación)."""
        a = np.asarray(X, dtype=np.float64)
        cache = {"A": [a], "Z": [], "M": []}
        n_layers = len(self.W)
        for i in range(n_layers):
            z = a @ self.W[i] + self.b[i]
            cache["Z"].append(z)
            if i < n_layers - 1:
                a = relu(z)
                if training and self.dropout > 0:
                    mask = (self.rng.random(a.shape) >= self.dropout) / (1.0 - self.dropout)
                    a = a * mask
                    cache["M"].append(mask)
                else:
                    cache["M"].append(None)
                cache["A"].append(a)
        probs = softmax(cache["Z"][-1])
        return probs, cache

    # --------------------------------------------------------------------- loss
    def loss(self, probs, y, sample_weight=None):
        n = len(y)
        sw = np.ones(n) if sample_weight is None else sample_weight
        ce = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))
        data_loss = np.sum(sw * ce) / np.sum(sw)
        reg = 0.5 * self.l2 * sum(np.sum(W * W) for W in self.W)
        return data_loss + reg

    # ----------------------------------------------------------------- backward
    def backward(self, probs, cache, y, sample_weight=None):
        """Retropropagación del error. Devuelve (grad_W, grad_b)."""
        n = len(y)
        sw = np.ones(n) if sample_weight is None else sample_weight
        # derivada de softmax + entropía cruzada: (p - y)
        delta = (probs - one_hot(y, self.n_classes)) * (sw / np.sum(sw))[:, None]
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            a_prev = cache["A"][i]
            gW[i] = a_prev.T @ delta + self.l2 * self.W[i]
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.W[i].T
                if cache["M"][i - 1] is not None:
                    delta = delta * cache["M"][i - 1]
                delta = delta * relu_grad(cache["Z"][i - 1])
        return gW, gb

    # ---------------------------------------------------------------- inferencia
    def predict_proba(self, X, batch_size=4096):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        out = [self.forward(X[i:i + batch_size], training=False)[0] for i in range(0, len(X), batch_size)]
        return np.concatenate(out) if out else np.zeros((0, self.n_classes))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    # ------------------------------------------------------------ persistencia
    def save(self, path, **meta):
        """Guarda pesos, sesgos y metadatos (normalización, clases, etc.) en .npz."""
        arrays = {f"W{i}": W for i, W in enumerate(self.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.b)})
        extra = {}
        for k, v in meta.items():
            if isinstance(v, np.ndarray):
                arrays[k] = v
            else:
                extra[k] = v
        arrays["layer_sizes"] = np.array(self.layer_sizes)
        arrays["config_json"] = np.array(json.dumps(
            {"dropout": self.dropout, "l2": self.l2, **extra}, ensure_ascii=False))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        """Devuelve (modelo, metadatos)."""
        data = np.load(path, allow_pickle=False)
        cfg = json.loads(str(data["config_json"]))
        model = cls(data["layer_sizes"].tolist(), dropout=cfg.get("dropout", 0.0), l2=cfg.get("l2", 0.0))
        n = len(model.W)
        model.W = [data[f"W{i}"] for i in range(n)]
        model.b = [data[f"b{i}"] for i in range(n)]
        meta = {k: data[k] for k in data.files
                if not (k[0] in "Wb" and k[1:].isdigit()) and k not in ("layer_sizes", "config_json")}
        meta.update(cfg)
        return model, meta


class Adam:
    """Optimizador Adam (Kingma & Ba, 2015) implementado a mano."""

    def __init__(self, model, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.model = model
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.t = 0
        self.mW = [np.zeros_like(W) for W in model.W]
        self.vW = [np.zeros_like(W) for W in model.W]
        self.mb = [np.zeros_like(b) for b in model.b]
        self.vb = [np.zeros_like(b) for b in model.b]

    def step(self, gW, gb):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for i in range(len(self.model.W)):
            self.mW[i] = self.b1 * self.mW[i] + (1 - self.b1) * gW[i]
            self.vW[i] = self.b2 * self.vW[i] + (1 - self.b2) * gW[i] ** 2
            self.mb[i] = self.b1 * self.mb[i] + (1 - self.b1) * gb[i]
            self.vb[i] = self.b2 * self.vb[i] + (1 - self.b2) * gb[i] ** 2
            self.model.W[i] -= self.lr * (self.mW[i] / c1) / (np.sqrt(self.vW[i] / c2) + self.eps)
            self.model.b[i] -= self.lr * (self.mb[i] / c1) / (np.sqrt(self.vb[i] / c2) + self.eps)


# ---------------------------------------------------------------------------
# Modelo jerárquico: 1 MLP que reconoce el ejercicio + 1 MLP de calidad
# (BIEN / MAL) especializada para cada ejercicio. Todas son la MLP de arriba.
#   P(ejercicio e, calidad q) = P(e) * P(q | e)
# ---------------------------------------------------------------------------
def _to_arrays(model, prefix):
    out = {f"{prefix}W{i}": W for i, W in enumerate(model.W)}
    out.update({f"{prefix}b{i}": b for i, b in enumerate(model.b)})
    out[f"{prefix}layer_sizes"] = np.array(model.layer_sizes)
    return out


def _from_arrays(data, prefix):
    sizes = data[f"{prefix}layer_sizes"].tolist()
    m = MLP(sizes)
    m.W = [data[f"{prefix}W{i}"] for i in range(len(sizes) - 1)]
    m.b = [data[f"{prefix}b{i}"] for i in range(len(sizes) - 1)]
    return m


class ExerciseModel:
    """Conjunto de MLPs que se guarda en un solo archivo .npz."""

    def __init__(self, exercise_keys, mean, std, exercise_mlp, quality_mlps, quality_cols=None,
                 meta=None):
        self.exercise_keys = list(exercise_keys)
        self.mean, self.std = mean, std
        self.exercise_mlp = exercise_mlp      # None si solo hay un ejercicio
        self.quality_mlps = quality_mlps      # {clave_ejercicio: MLP binaria}
        # columnas del vector de ventana que usa cada MLP de calidad
        self.quality_cols = quality_cols or {e: np.arange(len(mean)) for e in self.exercise_keys}
        self.meta = meta or {}

    @property
    def class_names(self):
        return [f"{e}:{q}" for e in self.exercise_keys for q in ("BIEN", "MAL")]

    def _norm(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        return (X - self.mean) / self.std

    def exercise_proba(self, X):
        Xn = self._norm(X)
        if self.exercise_mlp is None:
            return np.ones((len(Xn), 1))
        return self.exercise_mlp.predict_proba(Xn)

    def predict_proba(self, X):
        """Probabilidades de las 2·E clases (ejercicio:BIEN, ejercicio:MAL, ...)."""
        Xn = self._norm(X)
        pe = self.exercise_proba(X)
        out = np.zeros((len(Xn), 2 * len(self.exercise_keys)))
        for i, e in enumerate(self.exercise_keys):
            pq = self.quality_mlps[e].predict_proba(Xn[:, self.quality_cols[e]])
            out[:, 2 * i:2 * i + 2] = pe[:, i:i + 1] * pq
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def save(self, path):
        arrays = {"mean": self.mean, "std": self.std}
        if self.exercise_mlp is not None:
            arrays.update(_to_arrays(self.exercise_mlp, "ej__"))
        for e, m in self.quality_mlps.items():
            arrays.update(_to_arrays(m, f"cal_{e}__"))
            arrays[f"cal_{e}__cols"] = np.asarray(self.quality_cols[e])
        arrays["config_json"] = np.array(json.dumps(
            {"tipo": "jerarquico", "exercise_keys": self.exercise_keys,
             "class_names": self.class_names, **self.meta}, ensure_ascii=False))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        cfg = json.loads(str(data["config_json"]))
        if cfg.get("tipo") != "jerarquico":
            raise RuntimeError(f"{path} es de la versión anterior del modelo. Vuelve a entrenar: "
                               "python main.py entrenar")
        keys = cfg.pop("exercise_keys")
        cfg.pop("class_names", None)
        cfg.pop("tipo", None)
        ex = _from_arrays(data, "ej__") if "ej__layer_sizes" in data.files else None
        qual = {e: _from_arrays(data, f"cal_{e}__") for e in keys}
        cols = {e: data[f"cal_{e}__cols"] for e in keys}
        return cls(keys, data["mean"], data["std"], ex, qual, cols, cfg)
