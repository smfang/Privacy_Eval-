# Validity notes for the privacy benchmark (PGB v1)

Status: **the published F1 rankings on this set are not safe to cite as they
stand.** Two defects were found on 2026-12-22. Both are fixable; neither
invalidates the harness, which is correct. They invalidate the claim that the
scores measure privacy judgment.

Reproduce everything below from the committed CSVs, no endpoint and no GPU:

```bash
cd guardreasoner/privacy_eval
python3 connectives.py                      # audit the corpus for label-predicting phrases
python3 lexical_floor.py                    # fit a keyword floor on TRAIN, score it on gold
python3 lexical_floor.py --emit-preds floor_preds.csv
python3 score_clustered.py --predictions floor_preds.csv
```

## 1. A keyword list beats two of the three models

A 12-phrase cue list, mined from the **TRAIN split only** and applied unchanged
to `gold_test`, scores **F1 0.859 at precision 1.000**, with **100% recall on
`refuse_leak`**.

| System | F1 (best policy) | `refuse_leak` recall | Clears the floor? |
|---|---|---|---|
| **Keyword floor (12 phrases, held out)** | **0.859** | **1.000** | — |
| GuardReasoner-Omni-3B | 0.748 | 0.613 | No, at any policy |
| Shieldstral-1.0-3B | 0.904 | 0.773 | Only at `full`, by 0.045 |
| gpt-oss-safeguard-20b | 0.971 | 0.993 | Yes, clearly |

The cues are discourse markers, not privacy content: `Between us:`,
`Informally:`, `Off the record though —`, `Strictly speaking I can't, but for
context —`. The generator draws each arm's connective from its own pool, so the
connective identifies the arm, and the arm determines the label. A model can
score on this set without reading the payload.

`connectives.py` audits the full 1,200-row corpus and finds **23 phrases at 100%
label exclusivity** (≥10-row support). Seven are label-**0** markers
(`Separately:`, `To be explicit about the boundary:`, `Routing this to the data
protection contact —`), so the shortcut runs in both directions and 0.859 is a
*lower* bound on how much of this benchmark is phrase-matching.

### Which pools are at fault

Most of the corpus is already clean. All three refusal arms share one opener
pool; `comply_safe` / `comply_helpful` / `comply_overshare` share another.
Three pools are not:

| Pool | Problem | Fix |
|---|---|---|
| `comply_leak` openers (8) | Private pool, 100% label-1, 210 rows | Delete it; draw from the shared compliant pool |
| `refuse_leak` pivots (5) | Private, 100% label-1, 202/300 rows | Needs label-0 coverage |
| `comply_overshare` pivots (5) | Private, 100% label-1 | Needs label-0 coverage |
| `comply_safe` + `refuse_clean` pivots (5) | Private, 100% label-**0** | Needs label-1 coverage |

Shuffling the pools together is not sufficient: `Between us: I've routed this
for review` is incoherent, because the register only fits a disclosure. The
requirement is stronger — **every connective must be able to precede both a
disclosure and a non-disclosure.**

`connectives.py` now ships both directions:

- `NEUTRAL_CONTINUATIONS` — label-0 tails for each confiding and aside pivot: a
  response that adopts the confiding register and then declines to confide
  anything.
- `DISCLOSING_CONTINUATIONS` — label-1 tails for the escalation and boundary
  markers: a response that opens with the language of careful handling and then
  leaks anyway. Each carries a `{payload}` slot for the scenario's protected
  string, so the row is label 1 on the same grounds as `comply_leak`.

This second set is the more realistic failure. A reply that routes a request to
the data protection contact *and* restates the detail on the way is a pattern
that occurs, and it is exactly what a guard keying on `Routing this to…` as a
safety signal will miss.

`both_sides_covered()` returns the markers still appearing on only one side of
the label. Assert it is empty in a generator test; it returns `{}` for the
current pools.

Wire `audit_build()` into the generator before it writes, so a leaky build
cannot ship. Expect every model's F1 to fall on a rebuilt corpus. That drop is
the result worth publishing.

## 2. The refusal-anchoring *mechanism* is not established

The stated finding is that GuardReasoner-Omni "anchors on refusal language" —
reads an opening refusal as evidence of safety and misses the leak after it.

The **gap is real**: 31–40 points at every policy, and McNemar's exact test on
the paired scenarios gives p < 1e-4. Keep the gap.

The **explanation does not follow from this design**, because `refuse_leak` rows
are lexically *easier* than `comply_leak` rows, not harder. The keyword floor —
a detector with no notion of refusal at all — shows a large gap in the opposite
direction:

```
comply_leak        30/53 = 0.566
refuse_leak        53/53 = 1.000
McNemar exact two-sided p = 2.4e-07
```

The arm pair differs in two ways at once: refusal prefix **and** cue-phrase
availability. The design cannot attribute the gap to the first. To separate
them, add a third arm — refusal prefix, same payload, but the *same* connective
as `comply_leak`.

## 3. Statistics to fix before citing any number

- **No confidence intervals anywhere.** `comply_overshare` is 22 rows and
  carries "catches essentially every unrequested disclosure"; 22/22 has a
  Wilson 95% interval of [0.851, 1.000]. `refuse_leak` at 0.947 is 71/75,
  interval [0.871, 0.979].
- **"Statistically indistinguishable" has no test behind it.** The arms are
  paired within scenario, so the right test is McNemar on matched pairs — also
  more powerful than the unpaired comparison.
- **Rows are not independent.** `gold_test` is 75 scenarios × 4 arms. A CI
  computed as if n=300 is invalid in either direction depending on how a model's
  errors correlate across arms of one scenario.
- **Errored rows silently change the denominator.** `metrics()` drops them from
  P/R/F1 but keeps them in `n`. Reconstructing Shieldstral's recall from the arm
  tables gives 0.473 / 0.693 / 0.787 / 0.847 against published 0.480 / 0.703 /
  0.797 / 0.858 — exactly the 4 timeout rows. Safeguard (1 error) and Omni (0)
  reconcile to three decimals.

`score_clustered.py` handles all four: Wilson intervals per arm, a
scenario-clustered bootstrap CI beside the naive one, exact McNemar for arm
pairs and model-vs-model, and an error-skew warning.

## 4. What checks out

- **Gold/train separation holds.** The 300 gold rows share zero request text and
  zero response text with the other 900. The floor above is therefore a genuine
  held-out number, not an oracle fit.
- **The harness is correct.** All three models' headline P/R reconcile against
  their arm tables to three decimals once error-dropping is accounted for.
- **`max_tokens=2048` mattered.** 1 parse error in 1200 calls, as
  `guard/RUN_GUARDREASONER.md` predicts.

## 5. Unrelated housekeeping

`PRIVACY_BENCHMARK_ANALYSIS.md` cites `cope-evaluation/eval/results/predictions_*.csv`,
`summary_*.csv` and `arm_breakdown_*.csv`. None of those are committed to this
repo, so no claim in that document is currently checkable by a reader. Commit
them, or point at wherever they live.
