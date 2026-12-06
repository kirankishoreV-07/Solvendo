"""Shared steps: load -> block -> cheap name filter -> full features."""
import time

import numpy as np

from . import candidates as cand
from . import features as feat
from . import normalize


class Timer:
    def __init__(self, log):
        self.t0 = self.t = time.perf_counter()
        self.log = log

    def lap(self, msg):
        now = time.perf_counter()
        self.log(f"[{now - self.t0:6.2f}s] +{now - self.t:5.2f}s  {msg}")
        self.t = now

    def elapsed(self):
        return time.perf_counter() - self.t0


def build(a_path, b_path, cheap_cutoff, log=lambda m: None):
    T = Timer(log)
    A = normalize.load(a_path)
    B = normalize.load(b_path)
    T.lap(f"loaded + normalised {len(A):,} / {len(B):,} rows")

    if not A or not B:
        e = np.zeros(0, dtype=np.int64)
        T.lap("an input register is empty")
        return A, B, e, e, np.zeros((0, len(feat.FEATURES)), dtype=np.float32), T
    codes, from_ev = cand.candidates(A, B)
    ia = (codes // len(B)).astype(np.int64)
    jb = (codes % len(B)).astype(np.int64)
    T.lap(f"candidates {len(codes):,} ({int(from_ev.sum()):,} via evidence keys)")

    tsr = feat.name_scores(A, B, ia, jb)
    keep = (tsr >= cheap_cutoff) | from_ev
    ia, jb, tsr = ia[keep], jb[keep], tsr[keep]
    T.lap(f"cheap name filter -> {len(ia):,} survivors")

    X = feat.pair_features(A, B, ia, jb, tsr, feat.word_counts(A, B))
    T.lap("full features")
    return A, B, ia, jb, X, T
