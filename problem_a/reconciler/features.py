"""Pair features. Stage 1 is a vectorised name score for every candidate;
stage 2 computes the full evidence vector only for pairs that survive;
stage 3 adds 'competition' features from a first-round score."""
import math

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.process import cpdist

COMMON = 5  # a word seen >= 5 times in the two files is a real vocabulary word, not a typo

FEATURES = [
    "name_tsr", "name_ratio", "name_jw", "stem_sim", "ind_eq", "ind_conflict",
    "name_missing", "legal_eq", "legal_conflict", "jur_eq", "jur_conflict",
    "city_eq", "city_conflict", "addr_eq", "addr_conflict",
    "date_exact", "date_amb_match", "year_only_match", "date_conflict",
    "reg_eq", "reg_conflict", "core_jaccard",
    "stem_freq", "stem_real_diff", "ind_real_diff", "mid_eq", "mid_real_diff",
    "mid_any_diff", "n_core_diff", "date_freq", "addr_freq",
]
COMPETITION = ["p1", "gap_a", "rank_a", "strong_a", "gap_b", "rank_b", "strong_b"]


def name_scores(A, B, ia, jb):
    sa = [A[i].core_str for i in ia]
    sb = [B[j].core_str for j in jb]
    return cpdist(sa, sb, scorer=fuzz.token_sort_ratio, workers=1).astype(np.float32) / 100.0


def word_counts(A, B):
    c = {}
    for R in (A, B):
        for r in R:
            for w in r.core:
                c[w] = c.get(w, 0) + 1
    return c


def pair_features(A, B, ia, jb, tsr, freq):
    n = len(ia)
    X = np.zeros((n, len(FEATURES)), dtype=np.float32)
    sa = [A[i].core_str for i in ia]
    sb = [B[j].core_str for j in jb]
    X[:, 0] = tsr
    X[:, 1] = cpdist(sa, sb, scorer=fuzz.ratio, workers=1) / 100.0
    X[:, 2] = cpdist(sa, sb, scorer=JaroWinkler.normalized_similarity, workers=1)
    X[:, 3] = cpdist([A[i].stem for i in ia], [B[j].stem for j in jb],
                     scorer=fuzz.ratio, workers=1) / 100.0
    ind_sim = cpdist([A[i].industry for i in ia], [B[j].industry for j in jb],
                     scorer=fuzz.ratio, workers=1) / 100.0
    get = freq.get
    # How common is a shared date / address across both files? Sharing a value
    # carried by one company is strong evidence; sharing one carried by 30 is weak.
    dcount, acount = {}, {}
    for R in (A, B):
        for r in R:
            for d in r.dates:
                dcount[d] = dcount.get(d, 0) + 1
            if r.address:
                acount[r.address] = acount.get(r.address, 0) + 1
    for k in range(n):
        a = A[ia[k]]
        b = B[jb[k]]
        row = X[k]
        if a.industry and b.industry:
            same = ind_sim[k] >= 0.8 or a.industry.startswith(b.industry) or b.industry.startswith(a.industry)
            row[4] = same
            row[5] = not same
            row[24] = a.industry != b.industry and get(a.industry, 0) >= COMMON and get(b.industry, 0) >= COMMON
        row[6] = not (a.core and b.core)
        if a.legal and b.legal:
            row[7] = a.legal == b.legal
            row[8] = a.legal != b.legal
        if a.jur and b.jur:
            row[9] = a.jur == b.jur
            row[10] = a.jur != b.jur
        if a.city and b.city:
            row[11] = a.city == b.city
            row[12] = a.city != b.city
        if a.address and b.address:
            row[13] = a.address == b.address
            row[14] = a.address != b.address
            if row[13]:
                row[30] = math.log1p(acount[a.address])
        if a.dates and b.dates:
            shared = a.dates & b.dates
            if shared:
                row[29] = math.log1p(min(dcount[d] for d in shared))
                if a.date_ambiguous or b.date_ambiguous:
                    row[16] = 1
                else:
                    row[15] = 1
            else:
                row[18] = 1
        elif a.year and b.year:
            if a.year == b.year:
                row[17] = 1
            else:
                row[18] = 1
        if a.reg and b.reg:
            row[19] = a.reg == b.reg
            row[20] = a.reg != b.reg
        if a.core and b.core:
            sa_, sb_ = set(a.core), set(b.core)
            row[21] = len(sa_ & sb_) / len(sa_ | sb_)
            row[28] = len(sa_ ^ sb_)
        if a.stem and b.stem:
            fa, fb = get(a.stem, 0), get(b.stem, 0)
            row[22] = math.log1p(min(fa, fb))
            row[23] = a.stem != b.stem and fa >= COMMON and fb >= COMMON
        diff = a.middle ^ b.middle
        row[25] = not diff
        row[27] = len(diff)
        row[26] = sum(1 for w in diff if get(w, 0) >= COMMON)
    return X


def _group_stats(g, p):
    """For each pair: best score in its group, rank inside the group, # strong pairs."""
    order = np.lexsort((-p, g))
    gs = g[order]
    start = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(gs)]))
    rank = np.empty(len(p), dtype=np.float32)
    rank[order] = np.arange(len(p)) - first
    if len(g) == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z
    best = np.zeros(g.max() + 1)
    np.maximum.at(best, g, p)
    strong = np.zeros(g.max() + 1)
    np.add.at(strong, g, p >= 0.5)
    return best[g] - p, np.minimum(rank, 5), strong[g]


def competition(ia, jb, p):
    ga, ra, sa = _group_stats(ia, p)
    gb, rb, sb = _group_stats(jb, p)
    return np.column_stack([p, ga, ra, sa, gb, rb, sb]).astype(np.float32)


def registry_override(X, ia, jb):
    """Pairs whose equal registry digits are trusted enough to force a match:
    no hard conflict (jurisdiction, city, address, date) and the number links
    exactly one A row to one B row among the candidates."""
    col = {f: k for k, f in enumerate(FEATURES)}
    reg = X[:, col["reg_eq"]] == 1
    clash = (X[:, col["jur_conflict"]] + X[:, col["city_conflict"]]
             + X[:, col["addr_conflict"]] + X[:, col["date_conflict"]]) > 0
    ok = reg & ~clash
    if ok.any():
        na = np.bincount(ia[reg], minlength=int(ia.max()) + 1)
        nb = np.bincount(jb[reg], minlength=int(jb.max()) + 1)
        ok &= (na[ia] == 1) & (nb[jb] == 1)
    return ok


def veto_mask(X, names):
    """Pairs with a hard contradiction in a field the registers never disagree on
    for true pairs (they blank fields, they do not rewrite them)."""
    col = {f: k for k, f in enumerate(FEATURES)}
    m = np.zeros(len(X), dtype=bool)
    for n in names:
        m |= X[:, col[n]] == 1
    return m

