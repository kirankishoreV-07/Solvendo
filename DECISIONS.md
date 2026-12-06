# Decision log: where the first answer was not good enough

The brief warns that "the first answer a model gives you works, but is not good". These are the points where we changed direction, with the evidence that drove each change.

## Problem A
| # | First idea | What the data showed | Decision |
|---|---|---|---|
| 1 | Fuzzy-match names with one threshold | Name-only F1 is 0.865. About 5–6% of true pairs are renamed companies, and there are many look-alike decoys | Two kinds of evidence: name parts, and registry / date / address |
| 2 | Force a best match for every A row | 920 of the 2,500 key rows have no match, and 66 rows have 2–3 | Score each pair on its own and use a threshold |
| 3 | An external suggestion: "keep both candidates when scores are close" | Only 2.6% of rows have more than one true match, while decoys are common | Rejected. A second-stage model uses competition features instead |
| 4 | An external suggestion: "drop registry_ref, the numbers differ between files" | When both rows have one, the digits agree 142/142 | Kept: equal digits force a match |
| 5 | Treat a different industry word as a hard veto | Typos and abbreviations also produce mismatches in true pairs | A learned penalty, plus "both words common" vs "rare word" features |
| 6 | Re-estimate Fellegi–Sunter weights with EM at every run | Adds complexity and run time with no measured benefit | Only word frequencies adapt at run time; the model is fixed after validation |
| 7 | Report the model's own probability-based precision estimate | It cannot count true pairs that blocking never found | Report held-out (out-of-fold) numbers with bootstrap intervals |
| 8 | Parse every date string | `31/02/1990` and `0000-00-00` are junk shared by unrelated rows and caused false positives | Calendar-check dates; impossible ones count as missing |
| 9 | Many broad blocking keys (4.8M pairs, 20 s) | A key audit showed two keys made 4M pairs while finding 1 unique true pair | Removed them: 1.0M pairs, 4 s, same F1 |
| 10 | Logistic regression | Trees capture interactions (unlike name + exact date means renamed). F1 0.959 → 0.964 with the competition stage | Gradient-boosted trees, exported to JSON and evaluated in numpy (no scikit-learn at run time) |
| 11 | Deep trees (leaf-wise) | Tree evaluation took 16 s | Depth 5, 120 trees, and stage 2 only on pairs with stage-1 p ≥ 0.01: 3.4 s, same F1 |
| 12 | Exact-prefix keys for typos | The stress test showed recall falling with noise | SymSpell-style deletion keys: F1 at 30% noise 0.910 → 0.926 |
| 13 | Equal registry digits always force a match | An outside audit built two records with equal digits but clashing names, country, address and date; the rule matched them. On the full files the rule forced 19 pairs, 2 with country + city conflicts | Force only with no hard conflict and a one-to-one number. Key: 134/134 still forced, all true |
| 14 | Stop adding keys once the deletion keys landed | 61 key pairs never reached scoring; 5 were typos in the *industry* word or a lost space (`jororn ccables`, `ulmaviforgings`) | Exact stem + industry deletion variants, plus a no-space name key. A first version on every later word added 250k pairs (generic words like "global"); limited to the industry word: +6k pairs, +4 true pairs, F1 at 30% noise 0.926 → 0.941 |
| 15 | Pick the threshold with the best out-of-fold F1 | F1 is flat (0.968–0.970) from 0.5 to 0.85, so the "best" point is noise; on noisy copies 0.6–0.7 win | Ship 0.6. Folds are now grouped by connected records (an audit's request); this barely moved anything (2,500 rows → 2,498 groups) |
| 16 | Score all 600k pairs in one numpy call | Index arrays fall out of CPU cache | Score in batches of 65,536 rows: stage 1 4.3 s → 2.9 s, scores bit-identical |
| 17 | Assume the grader's Python is 3.10–3.13 | A default Python 3.14 Linux would have no matching bundled wheel | Bundled cp314 wheels too; tested 3.10–3.14 in clean offline containers, identical output |
| 18 | Crash-free only on realistic input | Header-only or no-match registers crashed on an empty array | Empty candidate set → empty `matches.csv`, exit 0 |
| 19 | Let the model learn field conflicts | In 1,649 true pairs the registers never disagree on registry, country, city or date; yet pairs with a country or registry clash still scored up to 0.97 | Country and registry clashes cap the score (removed 2 false positives, 0 true pairs lost). City and date vetoes added nothing, so left out |
| 20 | "Same date" / "same address" as yes-no features | Many remaining errors were renamed companies sharing a date or address; some addresses are shared by dozens of firms | Added how many records carry the shared value (Fellegi–Sunter frequency idea): F1 +0.002 on average over 3 splits |
| 21 | Train only on the clean sample | Hidden data may be noisier; the model never saw degraded twins of true pairs | Train on the sample plus two noisy copies (folds shared across copies): F1 0.9706 → 0.9727 over 4 splits, better on each; 30% noise 0.941 → 0.947 |
| 22 | Bigger model | 200–300 trees or depth 6 gave no gain | Kept 120 trees of depth 5 (3 s) |
| 23 | Trust one CV split | Changing only the fold split moved F1 by ±0.003, as much as some changes | Every late change was re-checked on 3–4 splits |
| 24 | Chase F1 0.98–0.99 | Ceiling analysis: 3.4% of true pairs have 37–1,000+ equally compatible candidates, so recall ≤ 0.966 and F1 ≤ 0.983 even with perfect precision; most remaining reachable errors are coin flips | Stopped. Tested and rejected a mutual-best rule (small, self-tuned gain) and twin-aware features (no gain over 4 splits) |

## Problem B
| # | First idea | What happened | Decision |
|---|---|---|---|
| 1 | Three debating agents | Adds complexity without improving evidence quality | One verification pass, then one deliberate overturn pass |
| 2 | Trust the cited source (c-07 cites ICAN) | The marking rule says only the authoritative document counts | Every verdict is cited to UNTC / WTO / NATO / the treaty text |
| 3 | First-read hypothesis: Hungary's ICC withdrawal lowers the count | The UNTC shows Hungary rescinded it on 29 May 2026 | The count stays 125; hypothesis overturned |
| 4 | Our own earlier note said a wrong answer at 0.95 costs 1.80 | Recomputed: it is 1.854 | Fixed in the plan and in the confidence policy |
| 5 | Cite the UNTC status table alone for Tonga (c-07, c-16) | An audit pointed to the depositary notification itself, C.N.269.2026: "TONGA: ACCESSION", effected 7 Jul 2026, in force for Tonga 5 Oct 2026 | Added as a second piece for both claims; it decides the act type and date directly, so confidence 0.93 → 0.95 |
| 6 | Cite the old ICC PDF for Art. 126 (c-09) | That URL no longer resolves | Re-cited to the ICC's current PDF (same wording, re-hashed); verdict and 0.82 unchanged |
| 7 | One `decisive_quote` field per piece | Some quotes mixed source text with our own counts and ellipses, so a reviewer could not find them verbatim | Split into `exact_excerpts` (machine-checked verbatim), `locator` and `analyst_note`; unverifiable claims now list `records_checked` and `left_open` |
