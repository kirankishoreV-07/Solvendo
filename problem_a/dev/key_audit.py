"""Which blocking keys produce how many pairs, and how many true pairs only they find."""
import csv, os, sys, time
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reconciler import normalize, candidates as C
d = sys.argv[1]
A = normalize.load(d + "/register_a.csv"); B = normalize.load(d + "/register_b.csv")
rows = list(csv.reader(open(d + "/sample_key.csv")))[1:]
ia = {r.rid: i for i, r in enumerate(A)}; jb = {r.rid: j for j, r in enumerate(B)}
truth = {(ia[a], jb[b]) for a, b in rows if b}
fams = defaultdict(set); sizes = defaultdict(int)
for fn in (C.name_keys, C.evidence_keys):
    idx = defaultdict(list)
    for j, r in enumerate(B):
        for k in fn(r): idx[k].append(j)
    for i, r in enumerate(A):
        for k in fn(r):
            js = idx.get(k, ())
            if len(js) <= C.MAX_BLOCK:
                sizes[k[0]] += len(js)
                for j in js:
                    if (i, j) in truth: fams[k[0]].add((i, j))
allfound = set().union(*fams.values())
print("total true found", len(allfound), "of", len(truth))
for f in sizes:
    others = set().union(*(v for g, v in fams.items() if g != f))
    print(f"{f:5s} pairs {sizes[f]:>10,}  true {len(fams[f]):5d}  unique-to-key {len(fams[f]-others):4d}")
