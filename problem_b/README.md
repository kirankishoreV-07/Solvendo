# Problem B: The Verifier

Files:
- `answers.json`: 30 verdicts with confidence, primary source and reasoning
- `claims_check.json`: expected score
- `evidence/`: the evidence ledger

The format checker passes: `python3 check_format.py answers.json claims.json`.

## Result
- **12 supported, 12 contradicted, 6 unverifiable.**
- Expected correct is about 28 (the sum of confidences is 27.69).
- Expected Brier is **0.142**: the average of each claim's expected Brier score under our own confidences.

## Method
1. **Primary sources only.** UN Treaty Collection depositary status pages and notifications, the treaty texts (Rome Statute Art. 126, BBNJ Art. 68(1)), WTO's own members and accession pages, and NATO's own member-country pages. News, Wikipedia and NGO pages (e.g. the ICAN release cited by c-07) were used at most as pointers to the official record, never as evidence.
2. **Atomic pieces.** Each claim was split into separately checkable facts. For example, c-10 is "withdrew *once*" plus "effective 4 Nov 2020", and the first piece fails because UNTC footnote 7 records a second withdrawal (C.N.71.2025, effective 27 Jan 2026). A claim is supported only if every piece holds.
3. **Fetch once, reuse.** One official record serves every related claim. The TPNW status page, for instance, serves c-07, c-15, c-16 and c-26.
4. **Overturn pass.** Every draft verdict was challenged by looking for:
   - newer depositary notifications
   - withdrawals taking effect before the as-of date
   - qualifiers ("once", "both", "currently")
   - the type of legal act (ratification vs accession, signatory vs party)

   It changed no final verdict, but it overturned two working assumptions. Hungary *rescinded* its ICC withdrawal (C.N.180.2026), so the Rome Statute still has 125 parties. And the 2025–26 withdrawals by other states only take effect in 2027.
5. **Ledger.** `evidence/ledger.json` stores, for every atomic piece:
   - the official URL
   - the document date
   - the retrieval time (UTC)
   - the exact deciding quote or table row
   - the verdict before and after the overturn pass
   - the SHA-256 of the saved source extract in `evidence/*.md`

   All 15 hashes were re-verified against the files, and every `exact_excerpts` string is machine-checked to appear verbatim in its file. Analyst counts and inferences live in a separate `analyst_note` field, and each piece has a `locator` (table, row, footnote or article). Unverifiable claims list `records_checked` and what they `left_open`.
6. **Confidence by evidence tier, never 1.0.**

   | Evidence | Confidence |
   |---|---|
   | Primary document decides it plainly | 0.92–0.96 |
   | Interpretation needed (c-09: Art. 126 gives the rule, not the date) | ~0.82 |
   | Unverifiable by construction (anonymous or closed sources) | 0.86–0.90 |
   | A public record exists but does not settle the claim (c-18) | 0.75 |

## Patterns we found in the false claims
- **Signatories reported as parties.** c-05: 137 vs 125. c-17: 130 vs 118. c-26: 96 vs 75.
- **Missed later events.** c-10: the second US withdrawal from Paris.
- **Wrong ordinals or years.** c-07: Tonga was the 75th party, not the 100th. c-14: Sweden joined in 2024. c-21: Comoros was the 165th WTO member.
- **Wrong legal act.** c-16: Tonga *acceded*; it never signed. Depositary notification C.N.269.2026 is titled "TONGA: ACCESSION" (in force for Tonga 5 October 2026).
- **Misquoted treaty text.** c-09: Art. 126 has no date. c-19: BBNJ says 120 days, not 60.
- **Stale counts.** c-02: the WTO has 166 members. c-28: BBNJ has 145 signatories.

## Judgement calls a reader might score differently
- **c-09 (contradicted, 0.82).** 1 July 2002 is the right date, but Art. 126 itself only states the rule that produces it.
- **c-18 (unverifiable, 0.75).** The public budget documents (A/80/6 Sect. 8, A/80/400) neither confirm nor deny a cut to the treaty section's staff.
- **UNTC timing.** The pages read "status as at 05-12-2026", one day after `as_of`. The only December entries are BBNJ ratifications on 2–3 Dec, which change no figure used here.
