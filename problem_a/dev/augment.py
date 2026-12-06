"""Noise-augmented training: add label-preserving noisy copies of both registers
(dev/stress.py's generator) to the training set, then evaluate out-of-fold on the
CLEAN data only. Folds are by A record id, shared across copies, so a test row's
noisy twin is never in training."""
import argparse, csv, os, random, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from reconciler import features as F, gbm, pipeline  # noqa: E402
from stress import perturb  # noqa: E402
from experiment import make_learner, prf, PRUNE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--copies", default="0.15:1,0.3:2", help="level:seed,...")
ap.add_argument("--save", default="")
ap.add_argument("--threshold", type=float, default=0.6)
ap.add_argument("--fold_seed", type=int, default=7)
args = ap.parse_args()
VETO = ["jur_conflict", "reg_conflict"]

rows = list(csv.reader(open(f"{args.data}/sample_key.csv")))[1:]
a_rows = sorted({a for a, _ in rows}); truth = {(a, b) for a, b in rows if b}
rng = np.random.default_rng(args.fold_seed)
fold_of = dict(zip(rng.permutation(a_rows), np.arange(len(a_rows)) % 5))

sets = []
tmp = tempfile.mkdtemp()
specs = [(0.0, 0)] + [tuple(map(float, c.split(":"))) for c in args.copies.split(",") if c]
for level, seed in specs:
    a, b = f"{args.data}/register_a.csv", f"{args.data}/register_b.csv"
    if level > 0:
        r = random.Random(int(seed))
        perturb(a, f"{tmp}/a.csv", level, r); perturb(b, f"{tmp}/b.csv", level, r)
        a, b = f"{tmp}/a.csv", f"{tmp}/b.csv"
    A, B, ia, jb, X, _ = pipeline.build(a, b, 0.6)
    aid = np.array([A[i].rid for i in ia]); bid = np.array([B[j].rid for j in jb])
    sets.append(dict(ia=ia, jb=jb, X=X, aid=aid, bid=bid,
                     y=np.array([(x, z) in truth for x, z in zip(aid, bid)], dtype=float),
                     k=np.isin(aid, a_rows), fold=np.array([fold_of.get(x, -1) for x in aid])))
    print(f"set level={level}: {len(ia):,} pairs", flush=True)

fit, pred = make_learner("gbm", 120, 5)

def cv(getX, mask_fn):
    outs = [np.zeros(len(s["y"])) for s in sets]
    for f in list(range(5)) + ["full"]:
        Xtr = np.vstack([getX(s)[m] for s in sets for m in [mask_fn(s) & s["k"] & ((s["fold"] != f) if f != "full" else True)]])
        ytr = np.concatenate([s["y"][m] for s in sets for m in [mask_fn(s) & s["k"] & ((s["fold"] != f) if f != "full" else True)]])
        m_ = fit(Xtr, ytr)
        for s, o in zip(sets, outs):
            sel = mask_fn(s) & ((s["fold"] == f) if f != "full" else ~s["k"])
            if sel.any():
                o[sel] = pred(m_, getX(s)[sel])
    return outs, m_

s1, m1 = cv(lambda s: s["X"], lambda s: np.ones(len(s["y"]), bool))
for s, p in zip(sets, s1):
    s["p1"] = p; s["X2"] = np.hstack([s["X"], F.competition(s["ia"], s["jb"], p)]); s["live"] = p >= PRUNE
s2, m2 = cv(lambda s: s["X2"], lambda s: s["live"])
for s, p in zip(sets, s2):
    sc = s["p1"].copy(); sc[s["live"]] = p[s["live"]]
    sc = np.where(F.registry_override(s["X"], s["ia"], s["jb"]), np.maximum(sc, 0.99), sc)
    sc = np.where(F.veto_mask(s["X"], VETO), np.minimum(sc, 0.01), sc)
    s["score"] = sc
c = sets[0]
for t in (0.5, 0.6, 0.7):
    sel = c["k"] & (c["score"] >= t)
    P, R, F1 = prf(set(zip(c["aid"][sel], c["bid"][sel])), truth)
    print(f"CLEAN out-of-fold t={t}: P={P:.4f} R={R:.4f} F1={F1:.4f}")
if args.save:
    gbm.save(args.save, {"cheap_cutoff": 0.6, "reg_rule": True, "veto": VETO, "prune": PRUNE,
                         "threshold": args.threshold, "features": F.FEATURES,
                         "stage1": gbm.export(m1), "stage2": gbm.export(m2)})
    print("saved", args.save)
