# Solvendo Internship 2026: Understanding and Approach

Deadline: **Sun 6 Dec 2026, 23:59 IST**. Both problems are required ("we want to see both").
Deliverable: `yourname.zip` with `problem_a/` and `problem_b/`, plus the raw prompt history.

---

## Problem A: The Reconciler (entity resolution)

### What they ask for
- Input: `register_a.csv` and `register_b.csv`, about 50k rows each, columns `record_id,name,jurisdiction,city,address_line,incorporated,registry_ref`.
- Output: `matches.csv` with no header and rows `A000123,B004567`. `run.sh a.csv b.csv out.csv` must run in **under 90 s on 1 core, offline, on a clean Linux box**, against a **hidden second pair of files**.
- Also send `claims.json` with our expected P/R/F1 and how we measured them. Scoring is F1 against hidden truth.

### What the data shows (measured, not assumed)
| Finding | Evidence | Consequence |
|---|---|---|
| ~37% of A rows have **no** match | 920 of 2,500 key rows are unmatched | A threshold is needed. Do not force a best match for every row. |
| **One-to-many** exists | 63 A rows have 2 matches, 3 have 3 (B has internal duplicates) | Do not enforce strict 1:1. Allow several B rows per A row when B rows are near-duplicates of each other. |
| Name noise | case, `Ltd/Limited/LTD`, `&/and`, `Intl./International`, `Pharma`, `Infra`, `Tech`, double spaces, typos (`Stele`, `Grantie`, `FisheriesA G`), truncation (`YORYER UNIT`) | Normalise legal suffixes and abbreviations, then fuzzy-match on characters and tokens. |
| **Renamed companies** | ~5–6% of true pairs have a completely different name (`RAVITH CHEMICALS LLC` ↔ `Bharan Allied Pigments LLC`) | Name-only matching caps recall around 94%. These pairs are linked by registry digits, the exact date, the address, and the city. |
| `registry_ref` digits are a key | When both are present (142 cases), `A88648104` ↔ `B88648104` has the same digits **142/142 correct**, with zero false hits | A strong rule. Use it first. |
| Dates in mixed formats, with a **DD/MM vs MM/DD trap** | `15/11/1981` ↔ `11/15/1981`; `ISO`, `2 Nov 1973`, year-only | Parse into a set of possible dates. Count it as agreement if any reading matches, and a year-only date as weak agreement. |
| City and address **swapped columns** | `city="34 Compound, Osaka", address="Osaka"` | Pull the city out of both fields. Map city codes (`DAL`, `SIN`, `CHI`, `BIR`, `Munchen`). |
| Empty names in B | `B: '' , SG, Singapore, 1982-10-12` matched | A non-name evidence path is needed. |
| **Hard negatives (decoys)** | Same stem, different industry word: `Ravika Brothers Minerals` ≠ `Ravika Brothers Glass`; `Xanuna National Systems` ≠ `...Cement`; same name but a different jurisdiction | The industry/product token carries a lot of weight. A mismatch there should be a heavy penalty. In the first 400 unmatched rows, 54 have a B lookalike with >0.85 similarity. These are exactly the "first answer works but is not good" trap. |

### Why the naive answer is "works but not good"
Fuzzy-matching names with a single threshold gets maybe F1 ~0.85. It misses renamed companies, accepts the industry-word decoys, breaks on swapped dates and columns, and is often too slow (a 50k × 50k comparison is 2.5 billion pairs).

### Planned pipeline (`python3` + standard library + numpy only, if it fits; numpy is easy to vendor)
1. **Normalise** each record: casefold, strip punctuation, canonicalise legal forms per jurisdiction (`pvt ltd`→`private limited`, `kk`→`kabushiki kaisha`, `llc`, `plc`...), expand abbreviations, split the name into *core tokens* (the distinctive stem), *industry tokens* and a *legal form*. Parse dates into candidate sets. Repair swapped city/address. Extract registry digits.
2. **Blocking** (multiple passes, take the union, then dedupe candidate pairs):
   - exact registry digits
   - first core token (plus a phonetic/trigram key, for typos)
   - sorted-token key
   - (jurisdiction or city) + exact date, for renamed companies
   - (city + address number) for renamed companies and empty names

   Target: recall of candidate pairs above 99.5% on the sample key, with a few hundred thousand pairs at most.
3. **Pair features**: Jaro-Winkler / token-set / char-trigram similarity on the core name, an industry-token agreement/conflict flag, legal-form compatibility, jurisdiction agree/conflict/missing, city agree, address agree, date agree (exact / any-reading / year-only / conflict), registry digits equal, and TF-IDF rarity of the shared tokens (a common token like `Global` is weak evidence; a rare stem like `Xanuna` is strong).
4. **Scoring**: start with Fellegi–Sunter style log-likelihood weights (interpretable, robust to unseen data). Then try a small logistic regression or gradient-boosted model trained on the sample key with cross-validation. Keep whichever generalises better across CV folds, not whichever looks best on the full key.
5. **Decision**: tune the threshold for F1. Assign each A row its best B. Also allow extra B rows only when they are near-duplicates of that best B (handles the one-to-many case without spraying pairs).
6. **Evaluation honesty** (they explicitly hint "think about what a sample can and cannot tell you"):
   - The key covers only 5% of A rows. Precision can only be measured on predicted pairs whose A row is in the key.
   - Hold out folds of the key (do not tune on what you report). Bootstrap 95% CIs for P/R/F1.
   - The hidden files may differ in noise mix. Avoid rules keyed to specific synthetic names. Report a slightly conservative number in `claims.json`.
7. **Packaging**: `run.sh`, `SETUP.md`, a timing test on 1 core (`taskset -c 0` in Docker `python:3-slim` with `--network none`), and `check_format.py` passing.

---

## Problem B: The Verifier (calibrated fact-checking)

### What they ask for
- Input: 30 claims (`claim_id, claim, stated_source, as_of = 2026-12-04`).
- Output: `answers.json` with `verdict` ∈ {supported, contradicted, unverifiable}, `confidence` ∈ [0.34, 1.0], `primary_source` and one line of `reasoning`. Also `claims_check.json` with expected #correct and expected Brier.
- **Scoring**: multi-class Brier. Confidence c goes on our verdict, (1−c)/2 on each of the other two.
  - right: `1.5(1−c)²`; wrong: `c² + (1−(1−c)/2)² + ((1−c)/2)²`
  - right at 0.95 → 0.004; wrong at 0.95 → 1.854. Compared with guessing (about 0.66), a hit at 0.95 gains about 0.66 but a miss loses about 1.19, so one confident miss wipes out roughly two confident hits.
- **A rule they mark against**: only the *authoritative document itself* counts (UNTC depositary record, the treaty text, WTO's own members page, NATO's own page). News reports and NGO press releases do not count.

### The traps already visible in the 30 claims
| Pattern | Claims | Trap |
|---|---|---|
| **Anonymous or undocumentable** sources | c-04, c-12, c-18, c-23, c-27, c-29 | No official document can settle these, so the answer is `unverifiable`. c-18 cites "UN budget documentation", which sounds official, so check it before writing it off. |
| **Wrong source type** | c-07 cites an *ICAN press release* (an NGO, not the depositary) | Even if the fact is true, verify it against UNTC. Its sibling c-16 says "signed *and subsequently ratified*". Tonga may have *acceded* without signing, which would make one of them contradicted. |
| **"Document says X" claims** | c-09 (Rome Statute Art. 126 "specifies 1 July 2002"), c-19 (BBNJ Art. 68(1) "60 days") | Read the article text itself. My prior: Art. 126 gives a *rule*, not a date, and BBNJ Art. 68 says **120** days. Both likely contradicted. |
| **"Currently / count" claims** that change over time | c-02 (WTO 164), c-05 (Rome 137), c-17 (ATT 130), c-26 (TPNW 96), c-28 (BBNJ 117 signatories) | Get the count *as of 4 Dec 2026* from the live depositary page. Watch for withdrawals: Hungary left the ICC in 2026; Burkina Faso, Mali and Niger announced withdrawals. |
| **Overlooked later events** | c-10 (US withdrew from Paris "on one occasion") | The second withdrawal (notified Jan 2025, effective Jan 2026) makes it *two*. Likely contradicted. |
| **Ordinal / date mismatches** | c-14 (Finland and Sweden "both 2023"), c-21 (Comoros "166th") | Finland 2023, Sweden 2024. Comoros was the 165th member and Timor-Leste the 166th. |
| Looks plain true, so verify anyway and give high confidence | c-01, c-03, c-06, c-08, c-11, c-13, c-15, c-20, c-22, c-24, c-25, c-30 | Each still needs a primary URL citation. |

These are my **unverified priors**. The point of the exercise is to replace each one with what the primary document says.

### Planned method
1. **Triage** each claim into (a) a documentable fact, (b) a "document text says X" claim, (c) undocumentable.
2. For each (a)/(b), fetch the **authoritative page** (UNTC `treaties.un.org` MTDSG chapter pages for Rome Statute, ATT, TPNW, Paris, BBNJ; `wto.org` members list; `nato.int` member countries page; the treaty PDFs for article text). Record the exact URL and the line that decides it.
3. Use a **second, independent source** only to check that we read the primary correctly, never as the citation.
4. **Calibrate** by evidence tier, not by gut:
   - read it in the primary document, unambiguous → 0.93–0.97
   - primary found but needs interpretation (e.g. sign vs accede, how withdrawals are counted) → 0.70–0.85
   - undocumentable by construction → `unverifiable` at 0.85–0.92
   - could not reach the primary → shrink toward 0.5

   Never use 1.0: the cost of being wrong at 1.0 is 2.0.
5. `claims_check.json`: expected correct = Σc. Expected Brier = the **average** of per-claim expected Brier under our own c. Explain this in the paragraph.
6. Run `check_format.py`.

---

## Order of work (not linear: the two run in parallel)
1. **Problem B first pass (~2 h)**: fast, independent, and it de-risks the submission. Can run in parallel with the A baseline.
2. **Problem A baseline (~1.5 h)**: normalise, block, score, threshold. Get a measured F1 on the key early.
3. **Problem A error analysis loop (~3 h)**: dump false negatives and false positives from the key, fix one failure class at a time (renames, decoys, dates, duplicates), and re-measure on held-out folds.
4. **Packaging and honesty (~1 h)**: timing on 1 core, clean-room Docker run, `claims.json` with CIs, `SETUP.md`, format checkers, export the prompt history.

---

## v2: The differentiated approach (chosen)

Guiding principle: be modern where it helps, be honest about what the data can prove, and say what we deliberately did *not* use.

### Problem A: a "self-adapting, decoy-aware" matcher
| # | Idea | Why it stands out |
|---|---|---|
| 1 | **Name anatomy**: split each name into `stem` / `industry word` / `legal form` | Catches the decoys (`Ravika Minerals` ≠ `Ravika Glass`) that a plain fuzzy match accepts |
| 2 | **Two evidence paths**: a *name path* plus an *identity-fingerprint path* (registry digits, exact date with day/month swap allowed, address + city) | Recovers the ~5–6% renamed companies and the empty-name rows that name-only matchers miss |
| 3 | **Self-adapting scorer**: Fellegi–Sunter weights re-estimated with EM **on the new files at run time** (Splink's model, implemented lean), blended with a small model trained on the sample key | The hidden test files are "data it has never seen". The model recalibrates itself to whatever noise mix they contain |
| 4 | **Graph resolution**: A–B links plus B–B near-duplicate links, so we can see which B rows are duplicates of each other | Handles the one-to-many cases cleanly instead of guessing |
| 5 | **Label-free self-estimate**: calibrated match probabilities, so the program predicts its own precision/recall on unlabelled files (expected precision = mean probability of the emitted pairs) | `claims.json` is backed by two independent estimates (sample key with bootstrap CI, and the model's own estimate), directly answering "what can a sample tell you" |
| 6 | **Robustness stress test**: a corruption generator (typos, swaps, truncation, format changes) re-noises our data, and we check the score holds | Evidence it generalises, not just fits the key |
| 7 | **Explainable output**: every pair carries a reason code (`REG_DIGITS+DATE`, `NAME_0.97+CITY`) in a debug file | Easy to discuss in the interview, easy to audit |

Rejected on purpose:
- **Embeddings or LLMs at run time**: too slow on one CPU core, no internet, and the synthetic names carry no meaning to embed.
- **Shipping full Splink**: a heavy dependency for a 90-second job. We use it as a **baseline to beat** and borrow its maths.

**Stack**:
- run time: Python 3.12, **Polars** (fast columnar data), **RapidFuzz** (C++ string similarity), NumPy
- training only: scikit-learn / LightGBM, with the weights exported to JSON so the run-time code needs no ML library
- packaging and testing: **uv** to lock and bundle wheels for offline install, pytest, and Docker `--network none --cpus 1` for the clean-room test

### Problem B: an "evidence ledger", not a guess list
| # | Idea | Why it stands out |
|---|---|---|
| 1 | **Primary-source allowlist** (treaties.un.org, wto.org, nato.int, treaty texts) | Enforces their marking rule mechanically, so a news site cannot sneak in |
| 2 | **Reproducible ledger**: Firecrawl scrapes each official page and saves a snapshot, a SHA-256 hash, the retrieval time and the exact decisive quote | Any verdict can be re-checked; shows research rigour |
| 3 | **Adversarial check**: one agent tries to *prove* the claim, a second tries to *break* it, and a judge decides using the ledger only | Counters the "first model answer works but is not good" trap; LLM overconfidence is well documented |
| 4 | **Trap taxonomy**: each claim is tagged (stale count, article misquote, wrong source type, ordinal error, anonymous source) | Shows we understood how the test was built |
| 5 | **Calibration by formula**: confidence comes from the evidence tier, and the expected Brier is computed per claim | Honest and optimal under their scoring rule |
| 6 | **Interactive evidence report** (one HTML page: claim → verdict → quote → link → confidence) | Attractive, quick for a recruiter to scan |

### Cross-cutting
- `DECISIONS.md`: a log of each time we rejected the model's first answer and why. This is what they said they want to discuss.
- Keep the raw prompt history untouched.

---

## v3: Merged with an external (ChatGPT) suggestion

Taken from it:
- **A**: rare-name-word-first blocking (verified: `ltd` appears in 10,220 B rows, `mahenust` in 110) and an **adaptive second pass** (3-letter fragments, date + location) used only for ambiguous or weak-name rows. Measure what the second pass recovers and what it costs in seconds.
- **B**: **split each claim into atomic pieces** (e.g. "once" vs "4 Nov 2020"), fetch each official record once and reuse it across related claims, then run an **overturn pass** on risky verdicts (later notices, cutoff date, signatory vs party).

Rejected or fixed:
- "Keep both candidates when the scores are close" was rejected. Only 66 of 2,500 key rows (2.6%) truly have more than one match, while look-alike decoys are common (54 among the first 400 unmatched rows). Rule instead: add a second B **only if it is a near-duplicate of the first B**.
- Address as evidence: agreed it is weak alone (3,733 B rows share an exact address). Use it only together with date / jurisdiction / city.
- B scraping stack: HTTPX + lxml is fine for static pages. Use Firecrawl / a browser fallback for treaties.un.org pages. Keep it as light tooling: the deliverable is `answers.json`, not a scraper product.

Still required from v2 (missing in the external plan): registry-digit rule, industry-word decoy veto, day/month swap, city/address swap, renamed-company path, honest P/R/F1 estimate with CIs, source-type rule (ICAN is not the depositary), calibration formula.

---

## FINAL DECISION (supersedes v2/v3 where they conflict)

Second external review checked against the data. Verified: 151 repeated registry-digit keys inside B; wrong at 0.95 = 1.854; the `RAVITH CHEMICALS` pair shares only country + city, so it is effectively unrecoverable. Accept that ceiling; do not chase it.

### Problem A: build this
1. **Clean**: names → stem / industry word / legal form; dates → all possible readings (an ambiguous day/month counts as weaker evidence); city/address swap repair; registry digits.
2. **Pass 1, fast shortlist**: registry digits; rarest name word first (`mahenust` before `ltd`); date + jurisdiction/city.
3. **Pass 2, wider search, only for hard rows** (missing/weak name, close or conflicting candidates): 3-letter fragments for typos; date + city + address together (address alone is weak).
4. **Score each A–B pair independently**:
   - name similarity (RapidFuzz), weighted by word rarity, which is **recomputed from the incoming files at run time** (the only part that adapts at run time)
   - registry digits are strong evidence; they still compete when a key repeats in B
   - an industry-word conflict is a **strong penalty, not a veto**
   - date / city / address / jurisdiction agree or conflict
   - weights from hand-set log-odds first, then **logistic regression** (scikit-learn, development only; the coefficients ship as JSON)
5. **Decide**: return every pair above the threshold (handles one-to-many). Experiment: compare against "best + near-duplicate B" and keep whichever has the better held-out F1.
6. **Measure**: K-fold on the sample key with bootstrap CIs. Ablations: name-only baseline vs + fallback vs + pass 2 (true pairs reaching scoring, F1, seconds). The stress test is a separate robustness check. `claims.json` = held-out numbers, slightly conservative.
7. **Ship**: Python + RapidFuzz + Bash; bundled Linux wheels + `uv.lock`; Docker `--network none`, pinned to one CPU, running the real `./run.sh`; `check_format.py`.

Dropped from v1: run-time EM retraining, B–B duplicate propagation, label-free precision estimate as the headline number, LightGBM.

### Problem B: build this
1. **Evidence ledger**: official URL, document date, retrieval time, the exact article/row, the saved original file + SHA-256. Firecrawl where it helps; the original PDF or table export for decisive evidence.
2. **Split each claim into atomic pieces** and check each one against the official record. Reuse a fetched record across related claims.
3. **One deliberate overturn pass** (replaces the three agents): look for a newer notice, a qualifier ("once", "currently"), and the legal action (accession vs ratification, signatory vs party). News/NGO pages are used only as pointers to the official record. Search the public records before declaring `unverifiable`.
4. **Confidence**: evidence tier as the starting point, adjusted for wording, date coverage and ambiguity; never 1.0.
5. `claims_check.json`: expected correct = Σc; expected Brier = **average** per-claim expected Brier.
6. Optional HTML view **only after** both files pass the checkers.

### Interview story
One company match that pass 2 recovered (with its cost in seconds), and one verdict that changed after the overturn pass found a better official record.

---

## Problem A runtime plan

Target **60 seconds or less** for the complete `run.sh` command on offline Linux with one CPU core. Solvendo's limit is **under 90 seconds**. Choose the configuration with the best held-out F1 among those that reliably meet the time target. Use runtime to break ties.

### Earlier prototype timings on the supplied files (Apple M4, 1 worker)
| Step | Time |
|---|---|
| Load both CSVs (stdlib `csv`) | 0.11 s |
| Normalise 100k names | 0.11 s |
| Build B index | 0.03 s |
| Blocking v1 (any rare word ≤400) | 1.0 s → 5.96M pairs, recall 93.1% |
| Blocking v2 (stem, prefixes, rest-of-name, registry, exact date; skip blocks >300) | 1.6 s → 8.58M pairs, **recall 95.9%** |
| Blocking v3 (stem+industry, stem+jurisdiction, + the rest) | 0.7 s → **3.45M pairs**, recall 95.0% |
| `cpdist` token_sort_ratio on 6M pairs | 4.1 s |
| `cpdist` WRatio on 6M pairs | 8.4 s (2× slower: use it only on survivors) |

These are component timings. Some labeled pairs have sparse or conflicting fields. Review missed pairs by category before deciding which candidate rules are worth adding.

### Independent candidate probe on both 50,000-row registers

| Cumulative candidate strategy | Pairs to score | Labeled matches reached |
|---|---:|---:|
| Exact normalized or sorted name and registry digits | 25,372 | 1,242 / 1,649 (75.32%) |
| Add rare tokens, address, and location plus full date | 5,779,464 | 1,580 / 1,649 (95.82%) |
| Add trigrams for rows without an exact-name candidate | 5,952,504 | 1,587 / 1,649 (96.24%) |
| Add trigrams for every row | 6,085,465 | 1,587 / 1,649 (96.24%) |

The probe took **4.30 seconds** on macOS for normalization, indexing, and enumerating the candidates. It evaluated candidate coverage across the supplied key. Hold out labeled rows before tuning or reporting final F1. The probe ended before match scoring and CSV output. The final single-core Linux runtime is pending.

### Implementation and validation

1. **Read and normalize each field once.** Build indexes on register B. Process A in batches and deduplicate candidates for each A row. Keep IDs and features compact so the pipeline avoids materializing millions of Python pair objects at once.
2. **Bound work where candidate lists get large.** Start with normalized names, registry digits, and selective compound keys such as city plus full date. Use rarer tokens or stronger compound keys to split broad blocks. Cap broad name searches by posting-list size and candidate count. Preserve registry-digit and other strong candidates independently of these caps. Measure additional labeled matches and candidates added by each rule.
3. **Score shortlisted pairs in two passes.** Batch paired comparisons with RapidFuzz `process.cpdist` and one worker. Try cheaper string comparisons first and calculate expensive features only for plausible pairs. Apply fuzzy-score cutoffs to name-based candidates. Route strong registry and address/date evidence through their own checks so weak name similarity cannot discard those pairs.
4. **Expand selectively with fixed work limits.** Try trigrams on rows with weak, missing or ambiguous name evidence. Compare that rule with broader expansion on held-out data, including rows with multiple correct matches. Tune the number and size of postings scanned and the number of candidates retained. Use fixed, data-dependent limits so slower hardware produces the same matches. Keep timing separate from match decisions.
5. **Budget the whole command.** Set initial budgets of 5 s for reading and normalization, 15 s for indexing and generating candidates, 30 s for scoring, 5 s for writing, and 5 s of internal buffer. Treat these as design targets and adjust from measured stage timings. Profile slow stages separately from the final runtime measurements.
6. **Test the submitted entry point on Linux.** Run `./run.sh register_a.csv register_b.csv matches.csv` in a fresh process with an available CPU pinned via `--cpuset-cpus` and networking disabled via `--network none`. Record end-to-end time, candidates per pass, and held-out F1. Run at least three times and report the slowest run. Also test a same-size input with unusually common name tokens and missing fields to expose candidate growth. Verify that repeated runs on the same input emit the same pairs and that the format checker passes.

References: [Entity-resolution blocking and filtering study](https://arxiv.org/abs/2202.12521), [Splink computational performance guide](https://moj-analytical-services.github.io/splink/topic_guides/blocking/performance.html), [RapidFuzz pairwise scoring](https://rapidfuzz.github.io/RapidFuzz/Usage/process.html#rapidfuzz.process.cpdist), [Docker CPU and network options](https://docs.docker.com/reference/cli/docker/container/run/).
