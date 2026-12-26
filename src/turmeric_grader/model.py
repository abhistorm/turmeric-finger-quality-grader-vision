"""NumPy MLP classifier written from scratch: manual backprop + Adam."""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, in_dim: int, hidden: int = 64, n_classes: int = 4,
                 seed: int = 0, lr: float = 3e-3, weight_decay: float = 1e-4):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.lr, self.wd = lr, weight_decay
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._t = 0
        self.mu = np.zeros(in_dim)
        self.sd = np.ones(in_dim)

    def _params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0)
        logits = h @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return z1, h, e / e.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 350,
            batch: int = 128) -> list[float]:
        self.mu, self.sd = X.mean(axis=0), X.std(axis=0) + 1e-9
        Xs = (X - self.mu) / self.sd
        n = len(Xs)
        rng = np.random.default_rng(123)
        history = []
        for epoch in range(epochs):
            perm = rng.permutation(n)
            total = 0.0
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                xb, yb = Xs[idx], y[idx]
                z1, h, prob = self._forward(xb)
                total += -np.log(prob[np.arange(len(idx)), yb] + 1e-12).sum()
                dlogits = prob.copy()
                dlogits[np.arange(len(idx)), yb] -= 1
                dlogits /= len(idx)
                dW2 = h.T @ dlogits + self.wd * self.W2
                db2 = dlogits.sum(axis=0)
                dh = (dlogits @ self.W2.T) * (z1 > 0)
                dW1 = xb.T @ dh + self.wd * self.W1
                db1 = dh.sum(axis=0)
                self._adam([dW1, db1, dW2, db2])
            history.append(float(total / n))
        return history

    def _adam(self, grads):
        self._t += 1
        params = self._params()
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = 0.9 * self._m[i] + 0.1 * g
            self._v[i] = 0.999 * self._v[i] + 0.001 * g * g
            mhat = self._m[i] / (1 - 0.9 ** self._t)
            vhat = self._v[i] / (1 - 0.999 ** self._t)
            p -= self.lr * mhat / (np.sqrt(vhat) + 1e-8)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward((X - self.mu) / self.sd)[2]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def colour_rule_baseline(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Hand rule a grader might use: vivid orange + low mould = top grade."""
    idx = {n: i for i, n in enumerate(feature_names)}
    vivid = X[:, idx["vivid_frac"]]
    mould = X[:, idx["mould_frac"]]
    bright = X[:, idx["brightness"]]
    pred = np.full(len(X), 2, int)
    pred[(vivid > 0.40) & (mould < 0.08)] = 0
    pred[(vivid > 0.10) & (pred == 2)] = 1
    pred[bright < 0.23] = 3
    return pred
