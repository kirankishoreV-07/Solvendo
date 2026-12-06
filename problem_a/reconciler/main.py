"""Entry point: python -m reconciler.main register_a.csv register_b.csv matches.csv"""
import os
import sys

import numpy as np

from . import features as F
from . import gbm, pipeline

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def run(a_path, b_path, out_path, model_path=MODEL):
    cfg = gbm.load(model_path)
    A, B, ia, jb, X, T = pipeline.build(a_path, b_path, cfg["cheap_cutoff"], log=log)
    if len(ia) == 0:                      # nothing plausible to compare: empty answer, not a crash
        open(out_path, "w").close()
        T.lap(f"no candidate pairs; wrote empty {out_path}")
        return
    p = gbm.Forest(cfg["stage1"]).predict(X)
    if cfg.get("stage2"):
        comp = F.competition(ia, jb, p)
        live = p >= cfg.get("prune", 0.0)
        p = p.copy()
        p[live] = gbm.Forest(cfg["stage2"]).predict(np.hstack([X[live], comp[live]]))
    T.lap("scored with gradient-boosted trees")
    if cfg.get("reg_rule"):
        p = np.where(F.registry_override(X, ia, jb), np.maximum(p, 0.99), p)
    if cfg.get("veto"):
        p = np.where(F.veto_mask(X, cfg["veto"]), np.minimum(p, 0.01), p)
    keep = p >= cfg["threshold"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        for i, j in zip(ia[keep], jb[keep]):
            f.write(f"{A[i].rid},{B[j].rid}\n")
    T.lap(f"wrote {int(keep.sum()):,} pairs to {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: run.sh register_a.csv register_b.csv matches.csv")
    run(*sys.argv[1:])
