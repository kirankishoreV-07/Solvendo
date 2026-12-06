"""Robustness check: add fresh, label-preserving noise to both registers, run the
shipped model unchanged, and score against sample_key.csv.

Noise per row (each independently, probability = level):
  name typo (swap/drop/duplicate a letter), case change, legal-form rewrite,
  drop city, drop address, drop date, re-format date, drop jurisdiction."""
import csv, os, random, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from reconciler.main import run  # noqa: E402

LEGAL_SWAP = {"Ltd": "Limited", "Limited": "Ltd", "LLC": "L.L.C.", "Inc": "Incorporated",
              "Pte Ltd": "Pte. Ltd.", "GmbH": "gmbh", "SA": "S.A.", "Corporation": "Corp."}


def typo(s, rng):
    if len(s) < 4:
        return s
    i = rng.randrange(1, len(s) - 1)
    op = rng.choice("swap drop dup".split())
    if op == "swap":
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if op == "drop":
        return s[:i] + s[i + 1:]
    return s[:i] + s[i] + s[i:]


def reformat(d, rng):
    import re
    m = re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", d)
    if m:
        y, mo, da = m.groups()
        return rng.choice([f"{da}/{mo}/{y}", f"{mo}/{da}/{y}", y])
    return d


def perturb(src, dst, level, rng):
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if rng.random() < level: r["name"] = typo(r["name"], rng)
        if rng.random() < level: r["name"] = rng.choice([r["name"].upper(), r["name"].lower(), r["name"].title()])
        if rng.random() < level:
            for a, b in LEGAL_SWAP.items():
                if r["name"].endswith(" " + a):
                    r["name"] = r["name"][: -len(a)] + b
                    break
        if rng.random() < level: r["city"] = ""
        if rng.random() < level: r["address_line"] = ""
        if rng.random() < level / 2: r["incorporated"] = ""
        if rng.random() < level: r["incorporated"] = reformat(r["incorporated"], rng)
        if rng.random() < level / 2: r["jurisdiction"] = ""
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(matches, key):
    rows = list(csv.reader(open(key)))[1:]
    ka = {a for a, _ in rows}; truth = {(a, b) for a, b in rows if b}
    pred = {tuple(l.strip().split(",")) for l in open(matches) if l.split(",")[0] in ka}
    tp = len(pred & truth); p = tp / max(len(pred), 1); r = tp / len(truth)
    return p, r, 2 * p * r / max(p + r, 1e-9)


if __name__ == "__main__":
    data = sys.argv[1]
    tmp = tempfile.mkdtemp()
    for level in (0.0, 0.1, 0.2, 0.3):
        rng = random.Random(42)
        a, b, out = f"{tmp}/a.csv", f"{tmp}/b.csv", f"{tmp}/m.csv"
        perturb(f"{data}/register_a.csv", a, level, rng)
        perturb(f"{data}/register_b.csv", b, level, rng)
        run(a, b, out, model_path=os.path.join(os.path.dirname(__file__), "..", "reconciler", "model.json"))
        p, r, f1 = score(out, f"{data}/sample_key.csv")
        print(f"STRESS extra-noise={level:.1f}  P={p:.4f} R={r:.4f} F1={f1:.4f}", flush=True)
