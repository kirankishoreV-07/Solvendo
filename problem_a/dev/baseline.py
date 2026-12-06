"""Name-only baseline on the same candidates: one fuzzy-name threshold, best F1 on the key."""
import csv, sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=True)
rows = list(csv.reader(open(sys.argv[2])))[1:]
keyA = {a for a, _ in rows}; truth = {(a, b) for a, b in rows if b}
aid, bid, tsr = z["aid"], z["bid"], z["X"][:, 0]
m = np.isin(aid, list(keyA))
for name, col in (("token_sort_ratio", 0), ("ratio", 1)):
    s = z["X"][:, col]
    best = max(((len({(a, b) for a, b, v in zip(aid[m], bid[m], s[m]) if v >= t} & truth), t,
                 len({(a, b) for a, b, v in zip(aid[m], bid[m], s[m]) if v >= t}))
                for t in np.arange(0.80, 1.001, 0.02)), key=lambda x: 2 * x[0] / (x[2] + len(truth)))
    tp, t, n = best
    print(f"name-only {name}: t={t:.2f} P={tp/n:.4f} R={tp/len(truth):.4f} F1={2*tp/(n+len(truth)):.4f}")
