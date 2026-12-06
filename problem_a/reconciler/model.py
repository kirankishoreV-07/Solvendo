"""Logistic regression in plain numpy (Newton / IRLS with L2).
Weights are stored as JSON, so the run-time needs no ML library."""
import json

import numpy as np


def expand(X):
    """Add a few interactions the linear model cannot express on its own."""
    tsr = X[:, 0:1]
    extra = np.hstack([
        tsr * tsr,
        tsr * X[:, 5:6],          # good name but industry differs (decoy)
        (1 - tsr) * X[:, 15:16],  # unlike name but exact date (renamed)
        (1 - tsr) * X[:, 19:20],  # unlike name but same registry digits
        X[:, 6:7] * X[:, 15:16],  # empty name + exact date
    ])
    return np.hstack([np.ones((len(X), 1), dtype=np.float32), X, extra]).astype(np.float64)


def fit(X, y, l2=1.0, iters=25):
    Z = expand(X)
    w = np.zeros(Z.shape[1])
    reg = l2 * np.eye(Z.shape[1])
    reg[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + reg @ w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def predict(w, X):
    return 1.0 / (1.0 + np.exp(-np.clip(expand(X) @ w, -30, 30)))


def save(path, w, threshold, cheap_cutoff, feature_names):
    with open(path, "w") as f:
        json.dump({"weights": list(map(float, w)), "threshold": threshold,
                   "cheap_cutoff": cheap_cutoff, "features": feature_names}, f, indent=1)


def load(path):
    with open(path) as f:
        d = json.load(f)
    return np.array(d["weights"]), d["threshold"], d["cheap_cutoff"]
