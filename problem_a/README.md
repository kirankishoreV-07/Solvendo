# Problem A: The Reconciler

`./run.sh register_a.csv register_b.csv matches.csv`. Setup is in `SETUP.md`; the expected score is in `claims.json`.

## Result (out-of-fold on sample_key.csv, 1,649 true pairs)

Folds are grouped: A rows that share a true B record stay in the same fold.

| Version | Precision | Recall | F1 |
|---|---|---|---|
| Name-only fuzzy threshold (same candidates) | 0.845 | 0.886 | 0.865 |
| v1: features + logistic regression | 0.987 | 0.923 | 0.954 |
| + name anatomy, word rarity, middle-word features | 0.991 | 0.930 | 0.959 |
| + gradient-boosted trees, second "competition" stage | 0.984 | 0.945 | 0.964 |
| + calendar-checked dates, registry-digit rule | 0.987 | 0.949 | 0.968 |
| + tighter blocking, cheap filter 0.6, shallow trees | 0.994 | 0.944 | 0.969 |
| + SymSpell-style deletion keys for typo-tolerant blocking | 0.992 | 0.948 | 0.970 |
| + industry-typo and glued-name keys, guarded registry rule, threshold 0.6 | 0.988 | 0.950 | 0.969 |
| + country / registry conflict veto, evidence-rarity features | 0.994 | 0.954 | 0.973 |
| **final** (+ trained on two extra noisy copies of the data; mean of 4 splits) | **0.991** | **0.955** | **0.973** |

The fold split alone moves F1 by about ±0.003, so the last three changes were each re-checked on 3–4 different splits:

| Version | Mean F1 over splits | Better on every split? |
|---|---|---|
| guarded rule + new keys (+ veto) | 0.9685 | baseline |
| + evidence-rarity features | 0.9706 | yes (or equal) |
| + noisy-copy training | **0.9727** (0.9722–0.9735) | yes |

The industry-typo keys reach 4 more true pairs but score the same on this clean sample. They are kept because they are clearly better on noisy data (next table). Recall cannot pass about 0.965: that is the share of true pairs any blocking key reaches. The rest are renamed companies with no shared evidence.

## How high can F1 go on this data? (ceiling analysis)
- **Recall ceiling 0.966.** 56 of the 1,649 true pairs (3.4%) share no evidence at all, only country and city with blanks elsewhere. For each such A row, 37 to 1,000+ B rows (median 513) are equally compatible, so even a perfect matcher with full knowledge of every field could not pick the right one.
- **F1 ceiling 0.983,** and only with zero false matches. **0.99 is mathematically out of reach** on this data; 0.98 would need every reachable pair right.
- **The reachable errors are mostly coin flips.** About 29 errors remain on reachable pairs (19 misses, 10 false matches):
  - 16 are renamed companies sharing a date or address. Even the sharpest evidence, a date unique in both files plus the same country and city, is a true match in only 3 of 5 cases.
  - 6 are identical names that the key marks as different companies (planted same-name decoys).
  - The rest are rare typos or truncations.
- **Ideas tested and rejected:**
  - a "mutual best candidate" acceptance rule (+0.0016, tuned on the same scores, so not trusted)
  - twin-aware competition features for duplicates inside a register (no gain over 4 splits)
  - bigger tree models (no gain)

  A realistic best is about 0.975–0.977; the shipped model is at 0.973.

## Robustness: does it hold on data it has never seen?
`dev/stress.py` adds fresh, label-preserving noise to **both** registers: typos, case changes, rewritten legal forms, dropped city / address / date / jurisdiction, and re-formatted dates. It then runs the shipped model unchanged.

| Extra noise per field | P | R | F1 |
|---|---|---|---|
| 0% (in-sample, not an honest estimate) | 0.996 | 0.963 | 0.979 |
| 10% | 0.991 | 0.952 | 0.971 |
| 20% | 0.990 | 0.932 | 0.960 |
| 30% | 0.989 | 0.908 | 0.947 |

Precision holds near 0.99 even at 30% noise. What falls is recall: evidence gets deleted and some typos escape blocking. The deletion keys raised F1 at 30% noise from 0.910 to 0.926; the industry-typo keys raised it again to 0.941, and noisy-copy training to 0.947. (The noisy copies use different random draws from the stress test, but the same noise generator, so part of that last gain is optimistic.) Thresholds 0.6–0.7 were best on the noisy copies, so 0.6 is shipped.

## Clean-room test
The real `./run.sh` was run in fresh `python:3.10-slim`, `3.11-slim`, `3.12-slim`, `3.13-slim` and `3.14-slim` containers (`linux/amd64`, `--network none`, `--cpus 1`, no numpy or rapidfuzz preinstalled):
- the bundled wheels were unpacked offline
- each run took 10–12.5 s wall time under x86 emulation on an ARM Mac
- all five outputs were byte-identical to the native macOS run
- `check_format.py` passed

## What the data taught us
- **About 37% of A rows have no match.** A threshold is needed; do not force a best match.
- **Some A rows have 2–3 true matches**, because B has duplicates. So every pair is scored on its own.
- **Look-alike decoys:** `Ravika Brothers Minerals` ≠ `Ravika Brothers Glass`; `Nirayx Exports` ≠ `Nirayx Imports`; `Marorn` ≠ `Marzon`. A difference between two *common* vocabulary words means a different company. A difference involving a *rare* word is usually a typo. Word frequencies are recomputed from the incoming files at run time.
- **The registers blank fields; they never rewrite them.** In all 1,649 true pairs, the two sides never disagree on registry number, country, city or date when both are filled (each has 2,000–20,000 disagreeing non-matching pairs). So a country or registry clash caps a pair's score at 0.01. City and date vetoes added nothing measurable and were left out as riskier on unseen data.
- **Renamed companies** (about 5–6% of true pairs) are linked only by registry digits, the exact date, or the address. A shared date or address is only as strong as it is rare: some addresses are shared by dozens of companies. Two features give the trees how many records in both files carry the shared date / address.
  - Registry digits: when both rows have a reference, equal digits were right 142 of 142 times. So equal digits force a match, but only with no country / city / address / date conflict and when the number links exactly one A row to one B row. This blocks a coincidental or re-used number from overriding clear contrary evidence (134 of the 142 still qualify, all true).
- **Dirty fields:**
  - day/month order varies (`15/11/1981` = `11/15/1981`); an ambiguous date counts as weaker evidence
  - impossible dates (`31/02/1990`, `0000-00-00`) are junk shared by unrelated rows, so they are treated as missing
  - city and address are swapped in some rows
  - 3-letter city codes (`DAL`, `SIN`)
  - legal forms are glued or split by typos (`HoldingsI ncorporated`, `Kabushik Kaisha`)

## Pipeline (`reconciler/`)
1. `normalize.py`: split each name into stem / middle words / industry word / legal form; parse dates into every possible reading; repair city/address; take the registry digits.
2. `candidates.py`: blocking.
   - name keys: stem + industry, stem + jurisdiction, prefix keys for typos, one-letter-deletion variants of the stem (SymSpell idea: any single typo shares a variant), exact stem + deletion variants of the industry word (`jororn ccables`, `dhanorn trdaing`), and the name with spaces removed (`ulmaviforgings`)
   - evidence keys: registry digits, exact date, exact address
   - blocks larger than 300 rows are skipped
   - result: 1.1M pairs out of 2.5 billion
   - empty inputs, or no plausible pair at all, give an empty `matches.csv` and exit 0
3. `features.py`: one vectorised RapidFuzz `cpdist` pass removes pairs with token-sort similarity < 0.6, unless an evidence key (or the no-space name key) found them (613k pairs left). Then 31 evidence features are computed per pair.
4. Stage 1: gradient-boosted trees (trained with scikit-learn during development on the sample plus two label-preserving noisy copies, exported to JSON, and evaluated in plain numpy by `gbm.py`, so scikit-learn is not needed at run time).
5. Stage 2: competition features (each pair's score relative to the other candidates of its A row and B row) and a second tree model. Pairs with stage-1 probability < 0.01 skip stage 2 (37k re-scored).
6. Equal registry digits force a match (guarded as above); a country or registry clash caps the score. Every pair with probability ≥ 0.6 is written out.

## Time (Apple M4, one core)

| Stage | Time |
|---|---|
| Load + normalise | 0.6 s |
| Blocking | 1.6 s |
| Cheap filter | 0.8 s |
| Features | 1.8 s |
| Trees (scored in batches of 65,536 rows to stay in CPU cache) | 3.0 s |
| **Total** | **≈8 s** (10–12.5 s in an emulated x86 Linux container on one CPU) |

## Reproduce the development work

```bash
pip install numpy rapidfuzz scikit-learn
python dev/experiment.py --data <dir with the two registers and sample_key.csv> --model gbm --stage2 --reg_rule --cheap 0.6 --iters 120 --depth 5 --threshold 0.6 --veto jur_conflict,reg_conflict
python dev/augment.py --data <dir> --copies 0.15:1,0.3:2 --save reconciler/model.json   # the shipped model
python dev/baseline.py dev/out/cache_0.6.npz <dir>/sample_key.csv
python dev/key_audit.py <dir>
python dev/stress.py <dir>
```

- `dev/experiment.py`: cross-validation, bootstrap intervals, writes the errors to `dev/out/errors.tsv`
- `dev/baseline.py`: the name-only baseline
- `dev/key_audit.py`: how many pairs each blocking key produces, and how many true pairs only it finds
- `dev/stress.py`: the robustness check above
- `dev/augment.py`: noisy-copy training, evaluated out-of-fold on the clean data only (folds by A id, shared across copies)

## Known limits
- **What is left is mostly irreducible.** Of the remaining out-of-fold errors, about 57 misses are renamed companies with no shared evidence; most of the rest are renamed companies whose shared date or address is sometimes real and sometimes coincidence, or B near-duplicates with identical names that the key marks as different companies. Bigger tree models (200–300 trees, depth 6) did not help.
- **Large blocks are skipped.** A key shared by more than 300 B rows is dropped. On this data the other keys still reach those pairs; a register full of one very common name with no location would lose recall here.
- **Unreachable renamed companies.** Some share only country and city; they cannot be told apart from thousands of other firms.
- **B near-duplicates.** Some are true second matches and some are not, with identical names and no conflicting field. The second stage resolves most of them, but a few remain coin flips.
