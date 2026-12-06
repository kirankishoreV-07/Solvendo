"""Blocking: cheap keys decide which A-B pairs are worth comparing.

Two families of keys:
  name keys      stem + industry, stem + jurisdiction, prefixes/suffixes (typos)
  evidence keys  registry digits, exact incorporation date, exact address
Pairs found through evidence keys are always scored, even with unlike names
(renamed companies, empty names). Blocks bigger than MAX_BLOCK are skipped:
a key shared by hundreds of rows says almost nothing.
"""
from collections import defaultdict

import numpy as np

MAX_BLOCK = 300


def _deletes(w):
    """The word plus its one-letter deletions (SymSpell). Keeping the word itself
    lets an extra letter on one side meet the clean word on the other."""
    if len(w) < 5:
        return (w,)
    return {w} | {w[:i] + w[i + 1:] for i in range(len(w))}


def name_keys(r):
    k = []
    if r.stem:
        k.append(("si", r.stem, r.industry))
        k.append(("sj", r.stem, r.jur or "*"))
        if r.industry:
            k.append(("pp", r.stem[:4], r.industry[:4]))        # typo late in a word
            k.append(("ss", r.stem[-4:], r.industry, r.jur))    # typo early in the stem
            # SymSpell-style deletion keys: any single typo (drop, extra letter, swap)
            # in the stem leaves at least one shared one-letter-deleted variant.
            ind = r.industry[:3]
            for d in _deletes(r.stem):
                k.append(("del", d, ind))
            # Exact stem + typo-tolerant industry word ("ccables", "trdaing").
            if r.industry != r.stem:
                for d in _deletes(r.industry):
                    k.append(("sw", r.stem, d))
    return k


def evidence_keys(r):
    k = []
    if r.reg:
        k.append(("reg", r.reg))
    for d in r.dates:
        k.append(("dt", d))
    if r.address:
        k.append(("ad", r.address))
    # Same name once spaces are removed ("ulmaviforgings" vs "ulmavi forgings").
    # Listed here so the pair skips the cheap word-order filter, which scores it low.
    if r.core_str:
        k.append(("ns", r.core_str.replace(" ", "")))
    return k


def _pairs(A, B, keyfn):
    index = defaultdict(list)
    for j, r in enumerate(B):
        for key in keyfn(r):
            index[key].append(j)
    ai, bj = [], []
    for i, r in enumerate(A):
        for key in keyfn(r):
            js = index.get(key)
            if js and len(js) <= MAX_BLOCK:
                ai.extend([i] * len(js))
                bj.extend(js)
    code = np.asarray(ai, dtype=np.int64) * len(B) + np.asarray(bj, dtype=np.int64)
    return np.unique(code)


def candidates(A, B):
    """Return (codes, from_evidence) where code = i * len(B) + j."""
    by_name = _pairs(A, B, name_keys)
    by_evidence = _pairs(A, B, evidence_keys)
    codes = np.union1d(by_name, by_evidence)
    from_evidence = np.isin(codes, by_evidence, assume_unique=True)
    return codes, from_evidence
