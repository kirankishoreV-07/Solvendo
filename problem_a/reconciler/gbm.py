"""Run-time evaluator for gradient-boosted trees exported to JSON (numpy only)."""
import json

import numpy as np


class Forest:
    def __init__(self, d):
        self.base = d["base"]
        self.trees = []
        for t in d["trees"]:
            idx = np.arange(len(t["feat"]), dtype=np.int32)
            leaf = np.asarray(t["leaf"], dtype=bool)
            self.trees.append({
                "feat": np.where(leaf, 0, t["feat"]).astype(np.int64),
                "thr": np.where(leaf, np.inf, t["thr"]).astype(np.float32),   # leaves always "go left"
                "left": np.where(leaf, idx, t["left"]).astype(np.int32),      # ...to themselves
                "right": np.where(leaf, idx, t["right"]).astype(np.int32),
                "value": np.asarray(t["value"], dtype=np.float64)})
        self.depth = d["max_depth"]

    def raw(self, X):
        """Level-by-level traversal; leaves point to themselves, so no masking is needed."""
        n, ncol = X.shape
        flat = np.ascontiguousarray(X, dtype=np.float32).ravel()
        base = np.arange(n, dtype=np.int64) * ncol
        out = np.full(n, self.base, dtype=np.float64)
        for t in self.trees:
            feat, thr, left, right = t["feat"], t["thr"], t["left"], t["right"]
            node = np.zeros(n, dtype=np.int32)
            for _ in range(self.depth):
                go_left = flat[base + feat[node]] <= thr[node]
                node = np.where(go_left, left[node], right[node])
            out += t["value"][node]
        return out

    def predict(self, X, batch=65536):
        """Score in row batches: the per-tree index arrays then stay in CPU cache.
        Each row's sum is unchanged, so results are identical to one big call."""
        out = np.empty(len(X), dtype=np.float64)
        for s in range(0, len(X), batch):
            out[s:s + batch] = self.raw(X[s:s + batch])
        return 1.0 / (1.0 + np.exp(-out))


def export(clf):
    """Convert a fitted sklearn HistGradientBoostingClassifier (binary)."""
    trees, depth = [], 0
    for (pred,) in clf._predictors:
        n = pred.nodes
        trees.append({"feat": n["feature_idx"].tolist(), "thr": n["num_threshold"].tolist(),
                      "left": n["left"].tolist(), "right": n["right"].tolist(),
                      "leaf": n["is_leaf"].astype(bool).tolist(), "value": n["value"].tolist()})
        depth = max(depth, int(pred.get_max_depth()))
    return {"base": float(np.ravel(clf._baseline_prediction)[0]), "trees": trees, "max_depth": depth + 1}


def save(path, d):
    with open(path, "w") as f:
        json.dump(d, f)


def load(path):
    with open(path) as f:
        return json.load(f)
