"""Development harness: cross-validated training and honest evaluation on sample_key.csv.

Precision is only measurable on predicted pairs whose A row is in the key
(the key lists ALL true matches for its 2,500 A rows). Folds split by A row."""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reconciler import features as F  # noqa: E402
from reconciler import gbm, model, pipeline  # noqa: E402


PRUNE = 0.01


def read_key(path):
    rows = list(csv.reader(open(path)))[1:]
    return {a for a, _ in rows}, {(a, b) for a, b in rows if b}


def prf(pred, truth):
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def make_learner(kind, args_iter=200, args_depth=6):
    if kind == "lr":
        return (lambda X, y: model.fit(X, y)), (lambda m, X: model.predict(m, X))
    from sklearn.ensemble import HistGradientBoostingClassifier

    def fit(X, y):
        return HistGradientBoostingClassifier(max_iter=args_iter, learning_rate=0.1, max_leaf_nodes=31, max_depth=args_depth,
                                              min_samples_leaf=30, l2_regularization=1.0,
                                              random_state=0).fit(X, y)
    return fit, (lambda m, X: m.predict_proba(X)[:, 1])


def cv(Xm, y, in_key, fold, folds, fit, pred):
    """Out-of-fold scores on key rows; a full-key model scores every other pair."""
    out = np.zeros(len(y))
    for f in range(folds):
        m = fit(Xm[in_key & (fold != f)], y[in_key & (fold != f)])
        out[fold == f] = pred(m, Xm[fold == f])
    full = fit(Xm[in_key], y[in_key])
    out[~in_key] = pred(full, Xm[~in_key])
    return out, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cheap", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--model", choices=["lr", "gbm"], default="gbm")
    ap.add_argument("--stage2", action="store_true")
    ap.add_argument("--cache", action="store_true", help="reuse dev/out/cache.npz")
    ap.add_argument("--save", default="")
    ap.add_argument("--reg_rule", action="store_true")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--veto", default="", help="comma list of conflict features that cap the score at 0.01")
    ap.add_argument("--threshold", type=float, default=None,
                    help="fix the threshold instead of picking the best out-of-fold one")
    args = ap.parse_args()
    os.makedirs("dev/out", exist_ok=True)
    cache = f"dev/out/cache_{args.cheap}.npz"

    if args.cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        ia, jb, X, aid, bid = z["ia"], z["jb"], z["X"], z["aid"], z["bid"]
    else:
        A, B, ia, jb, X, T = pipeline.build(f"{args.data}/register_a.csv", f"{args.data}/register_b.csv",
                                            args.cheap, log=print)
        aid = np.array([A[i].rid for i in ia])
        bid = np.array([B[j].rid for j in jb])
        np.savez(cache, ia=ia, jb=jb, X=X, aid=aid, bid=bid)

    a_rows, truth = read_key(f"{args.data}/sample_key.csv")
    in_key = np.isin(aid, list(a_rows))
    y = np.array([(a, b) in truth for a, b in zip(aid, bid)], dtype=np.float64)
    reach = int(y[in_key].sum())
    print(f"pairs scored {len(ia):,}; true pairs reaching scoring {reach}/{len(truth)} = {reach/len(truth):.4f}")

    keys = sorted(a_rows)
    rng = np.random.default_rng(7)
    # Grouped folds: A rows that share a true B record (duplicates inside A) stay in
    # the same fold, so no test entity is seen in training through its twin.
    parent = {a: a for a in keys}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first_a = {}
    for a, b in sorted(truth):
        if b in first_a:
            parent[root(a)] = root(first_a[b])
        else:
            first_a[b] = a
    comps = sorted({root(a) for a in keys})
    comp_fold = dict(zip(rng.permutation(comps), np.arange(len(comps)) % args.folds))
    fold_of = {a: comp_fold[root(a)] for a in keys}
    print(f"grouped folds: {len(keys)} key A rows in {len(comps)} connected groups")
    fold = np.array([fold_of.get(a, -1) for a in aid])

    fit, pred = make_learner(args.model, args.iters, args.depth)
    score, m1 = cv(X, y, in_key, fold, args.folds, fit, pred)
    m2 = None
    if args.stage2:
        # Stage 2 only re-scores pairs stage 1 did not already rule out (speed);
        # competition features still see every pair.
        X2 = np.hstack([X, F.competition(ia, jb, score)])
        live = score >= PRUNE
        print(f"stage 2 re-scores {int(live.sum()):,} of {len(score):,} pairs; "
              f"true pairs pruned: {int(y[in_key & ~live].sum())}")
        s2, m2 = cv(X2[live], y[live], in_key[live], fold[live], args.folds, fit, pred)
        score = score.copy()
        score[live] = s2

    reg = X[:, F.FEATURES.index("reg_eq")] == 1
    print(f"registry-digit pairs on key rows: {int((reg & in_key).sum())}, true: {int(y[reg & in_key].sum())}")
    if args.reg_rule:
        ok = F.registry_override(X, ia, jb)
        print(f"guarded registry rule: {int((ok & in_key).sum())} key pairs forced, true {int(y[ok & in_key].sum())}")
        score = np.where(ok, np.maximum(score, 0.99), score)

    if args.veto:
        v = F.veto_mask(X, args.veto.split(","))
        print(f"veto {args.veto}: {int((v & in_key).sum())} key pairs capped, true among them {int(y[v & in_key].sum())}")
        score = np.where(v, np.minimum(score, 0.01), score)

    best = None
    for t in np.arange(0.1, 0.91, 0.05):
        pset = {(a, b) for a, b, s, k in zip(aid, bid, score, in_key) if k and s >= t}
        p, r, f1 = prf(pset, truth)
        print(f"  t={t:.2f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}  n={len(pset)}")
        if best is None or f1 > best[3]:
            best = (round(float(t), 2), p, r, f1)
    if args.threshold is not None:
        t = args.threshold
        pset = {(a, b) for a, b, s, k in zip(aid, bid, score, in_key) if k and s >= t}
        best = (t, *prf(pset, truth))
    print(f"BEST out-of-fold [{args.model}{' +stage2' if args.stage2 else ''}]: "
          f"t={best[0]} P={best[1]:.4f} R={best[2]:.4f} F1={best[3]:.4f}")

    pred_all = {(a, b) for a, b, s, k in zip(aid, bid, score, in_key) if k and s >= best[0]}
    by_p, by_t = {}, {}
    for a, b in pred_all:
        by_p.setdefault(a, set()).add(b)
    for a, b in truth:
        by_t.setdefault(a, set()).add(b)
    stats = []
    for _ in range(1000):
        tp = npred = ntrue = 0
        for a in rng.choice(keys, size=len(keys), replace=True):
            pp, tt = by_p.get(a, set()), by_t.get(a, set())
            tp += len(pp & tt); npred += len(pp); ntrue += len(tt)
        p, r = tp / max(npred, 1), tp / max(ntrue, 1)
        stats.append((p, r, 2 * p * r / max(p + r, 1e-9)))
    lo, hi = np.percentile(np.array(stats), [2.5, 97.5], axis=0)
    print(f"95% bootstrap CI  P [{lo[0]:.4f},{hi[0]:.4f}]  R [{lo[1]:.4f},{hi[1]:.4f}]  F1 [{lo[2]:.4f},{hi[2]:.4f}]")
    json.dump({"model": args.model, "stage2": args.stage2, "threshold": best[0], "P": best[1], "R": best[2],
               "F1": best[3], "ci_low": lo.tolist(), "ci_high": hi.tolist(), "reach": reach / len(truth)},
              open(f"dev/out/result_{args.model}{'_s2' if args.stage2 else ''}.json", "w"), indent=1)

    np.save("dev/out/oof_score.npy", score)
    sc = {(a, b): s for a, b, s, k in zip(aid, bid, score, in_key) if k}
    with open("dev/out/errors.tsv", "w") as f:
        f.write("type\tscore\ta\tb\n")
        for a, b in sorted(truth - pred_all):
            f.write(f"FN\t{sc.get((a, b), -1):.3f}\t{a}\t{b}\n")
        for a, b in sorted(pred_all - truth):
            f.write(f"FP\t{sc[(a, b)]:.3f}\t{a}\t{b}\n")

    if args.save:
        if args.model != "gbm":
            raise SystemExit("--save supports gbm only")
        out = {"cheap_cutoff": args.cheap, "reg_rule": args.reg_rule, "prune": PRUNE, "threshold": best[0], "features": F.FEATURES,
               "stage1": gbm.export(m1), "stage2": gbm.export(m2) if m2 is not None else None}
        gbm.save(args.save, out)
        print("saved", args.save)


if __name__ == "__main__":
    main()
