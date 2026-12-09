# Results and manual inspection

## Results (2026-11-26)

LDA (lambda=0.7, mu=50, 100 topics) and the LLM prompt were set before running and not tuned on these labels.

**Within-document passage retrieval**, macro-averaged over the 6 categories that have a regex
(same set for every method):

| Method / phrasing | MAP | P@1 | R@5 |
|---|---|---|---|
| **lda / keywords** | **0.691** | **0.626** | **0.800** |
| ql / keywords | 0.633 | 0.561 | 0.762 |
| bm25 / keywords | 0.620 | 0.537 | 0.755 |
| embedding / keywords | 0.618 | 0.523 | 0.760 |
| regex | 0.580 | 0.518 | 0.678 |
| embedding / question | 0.534 | 0.423 | 0.695 |
| lda / question | 0.487 | 0.383 | 0.628 |
| bm25 / question | 0.440 | 0.356 | 0.561 |
| ql / question | 0.421 | 0.327 | 0.542 |
| random | 0.054 | 0.014 | 0.066 |

All 8 categories: `results/retrieval_overall_macro.csv` (lda/keywords 0.592, embedding/keywords 0.549, bm25/keywords 0.540).

**LLM re-ranker** (sample: 40 annotated docs per category, all 8 categories, user-question phrasing,
LLM re-ranks the top 10 embedding passages):

| Method | MAP | P@1 | R@5 |
|---|---|---|---|
| embedding (same sample) | 0.484 | 0.372 | 0.637 |
| **embedding + LLM re-rank** | **0.594** | **0.506** | **0.724** |

Largest gains: arbitration 0.32 to 0.58, data transfer on sale 0.68 to 0.92, reduced claim window 0.78 to 0.93.
Third-party sharing barely moves (0.24 to 0.26, 0.36 to 0.39). R@10 is identical (0.749) because the LLM only reorders the top 10.

**Clause detection** (document score = best passage score), mean over categories:

| Method / phrasing | ROC-AUC | AP |
|---|---|---|
| embedding / keywords | **0.902** | 0.522 |
| lda / keywords | 0.899 | **0.544** |
| regex | 0.890 | 0.462 |
| bm25 / keywords | 0.885 | 0.508 |
| random | 0.667 | 0.180 |

On the LLM sample (positives + 100 negatives per category): embedding 0.894 ROC-AUC, LLM 0.898. At
P(yes) >= 0.5 the LLM detector gets precision 0.69, recall 0.80.

Observations:

1. **LDA smoothing is the best single first-stage method.** With the same keyword queries it beats
   plain query likelihood (0.691 vs 0.633 MAP), so the topic term is doing real work: it rewards passages
   about the right topic even when they miss some query words. The big wins are data transfer on sale
   (0.68 to 0.90) and reduced claim window (0.86 to 0.93).
2. **Wording matters more than the method for everything lexical.** BM25, QL and LDA drop 0.15 to 0.2 MAP
   moving from keywords to a natural question. Embeddings degrade least, and the LLM re-ranker recovers
   the most for natural questions, which is how real users ask.
3. **An LLM helps ranking, not detection.** Re-ranking lifts MAP by 0.11 and P@1 by 0.13, but detection
   AUC is unchanged: if the clause is in the document, embeddings already put a strong candidate near the top.
4. **The regex is a strong baseline** where it exists, but binary: no ranking among matches and nothing
   for categories without a pattern. As a detector it has high recall (0.81 to 1.00) and low precision (0.37 to 0.64).
5. **Third-party sharing is hard for every method, including the LLM** (MAP 0.23 to 0.39). Policies
   mention third parties everywhere; the categories differ by *purpose* (operational vs advertising).
6. **Random gets ROC-AUC 0.67 on detection.** Longer documents have more passages, so their best score
   is higher by chance, and documents with these clauses tend to be long Terms of Service.
7. **Annotations are incomplete.** ToS;DR usually quotes one passage per point, often a summary line.
   On TikTok's terms, BM25 and embeddings rank the full arbitration section first and the annotated summary
   7th and 10th; the LLM moves it to 3rd. Measured precision understates real precision, by roughly
   a factor of two on the top-5 sample (see [Manual inspection](#manual-inspection-of-missing-annotations)).

## Manual inspection of missing annotations

ToS;DR reviewers quote one passage per point, so a retrieved passage with no quote is counted as wrong
even when it states the clause. To measure how much that matters, we checked the top results by hand.

**Method.** `inspect_sample export` takes 5 annotated documents per category (8 categories, 40 documents,
seed 7) and writes each method's top-5 passages to `results/manual_inspection.csv` (445 rows; user-question
phrasing, the script default). 75 rows are already labeled relevant by ToS;DR. The other 370 were judged
1 or 0 in `manual_relevant`, and `inspect_sample score` compares precision with the original and corrected labels:
```bash
.venv/bin/python -m clausefinder.inspect_sample score results/manual_inspection.csv
```

**Rubric.** A passage is relevant (1) if it states the practice from the category's ToS;DR case in that
document, so a user searching the topic would want to see it. Headings, procedural detail and passages that only
mention a related topic are 0.

| Category | Counts as relevant |
|---|---|
| arbitration | Disputes must go to binding arbitration, or court/jury trial is waived. Hearing location, rules and fees are 0. |
| class_action_waiver | Claims limited to an individual basis, or class/representative actions barred. |
| auto_renewal | A paid subscription renews or a card is billed on a recurring basis. Text-alert auto-renewal is 0. |
| reduced_claim_window | A deadline for bringing claims. |
| third_party_sharing_operational | Data goes to service providers or processors that help run the service. |
| third_party_sharing_nonessential | Data goes to advertisers, ad networks or business partners. |
| data_from_third_parties | The company collects information about you from other sources. |
| data_transfer_on_sale | Data may be transferred in a merger, acquisition or bankruptcy. |

**Results.** Precision of the top-5 passages (the regex returns only its matches, so it has fewer rows):

| Method | Rows | P (ToS;DR labels) | P (corrected) | Change |
|---|---|---|---|---|
| bm25 | 200 | 0.105 | 0.255 | 2.4x |
| embedding | 200 | 0.155 | 0.325 | 2.1x |
| regex | 45 | 0.511 | 0.867 | 1.7x |

Of the 313 distinct unannotated passages judged, **55 (18%) were relevant**. By category:

| Category | Unannotated judged | Relevant | Share |
|---|---|---|---|
| third_party_sharing_nonessential | 43 | 13 | 30% |
| class_action_waiver | 38 | 11 | 29% |
| third_party_sharing_operational | 42 | 12 | 29% |
| data_from_third_parties | 45 | 12 | 27% |
| auto_renewal | 34 | 3 | 9% |
| arbitration | 33 | 2 | 6% |
| data_transfer_on_sale | 39 | 2 | 5% |
| reduced_claim_window | 39 | 0 | 0% |

**Analysis.**

1. **Measured precision understates real precision.** Correcting the labels raises every method's precision by
   1.7x to 2.4x, so the reported absolute precision numbers are lower bounds. Embeddings gain slightly less
   than BM25's relative gain but more in absolute terms (+0.170 vs +0.150), and the method ordering
   (regex > embedding > bm25) does not change. Per-category comparisons do shift: BM25 and embedding tie on class action waiver before correction (0.20 each) and BM25 leads after (0.56 vs 0.32), because BM25 retrieves more of the unlabeled restatements.
2. **Missing labels are concentrated where the clause is described in many places.** Third-party sharing, class
   action waiver and data from third parties lose 27% to 30% of their judged passages. Policies restate the same
   waiver in a heading, a summary and an enforceability section, and ToS;DR quotes only one. Arbitration, auto
   renewal, data transfer on sale and reduced claim window lose 0% to 9%: they usually have one distinctive stock sentence that
   reviewers quote. This matches the observation above that the sharing categories look hard for every method
   (MAP 0.23 to 0.39): part of that difficulty is missing labels, not only retrieval error.
3. **Class action waiver shows the largest single effect for BM25** (precision 0.20 to 0.56). BM25 returns the
   adjacent passages that restate the waiver or announce it in a heading, and all of them are correct.
4. **The regex baseline benefits less in relative terms but is not directly comparable.** It returns only passages
   that match its pattern (45 rows, 2 to 17 per category), so its precision measures the passages it returns and says
   nothing about recall.

**Sensitivity.** 20 of the 55 relevant calls were borderline (mostly passages about storing data on hosting
providers, ad-network data collection and information exchange for fraud protection). If all 20 are set to
not relevant, 35 relevant passages are missing and corrected precision becomes 0.210 (bm25), 0.280 (embedding)
and 0.822 (regex): still 1.6x to 2.0x the original, with the same ordering.

### Second-judge agreement
 
To make the manual labels more reliable, a second judge independently labeled a sample of the same passages
with the same rubric, without seeing the first judge's labels. `clausefinder/agreement.py` draws 10 unannotated
passages per category (80 total), balancing relevant and non-relevant passages so the agreement score is stable.
 
| Category | n | Agreement | Kappa |
|---|---|---|---|
| arbitration | 10 | 90% | 0.62 |
| auto_renewal | 10 | 100% | 1.00 |
| class_action_waiver | 10 | 90% | 0.80 |
| data_from_third_parties | 10 | 90% | 0.80 |
| data_transfer_on_sale | 10 | 100% | 1.00 |
| reduced_claim_window | 10 | 100% | n/a* |
| third_party_sharing_nonessential | 10 | 100% | 1.00 |
| third_party_sharing_operational | 10 | 90% | 0.80 |
| **All** | **80** | **95%** | **0.89** |
 
\*Both judges marked all 10 passages not relevant, so kappa (agreement beyond chance) is undefined.
 
The two judges agreed on 76 of 80 passages (Cohen's kappa 0.89, "almost perfect"), so the labels are consistent
across reviewers. The 4 disagreements were further reviewed and settled; the final labels add two relevant
passages (one data_from_third_parties, one third_party_sharing_operational), which the tables above include.
Per-category kappa rests on 10 passages each, so only the overall figure should be read as a measurement.
 
```bash
.venv/bin/python -m clausefinder.agreement score   # agreement table; disagreements in results/agreement/
```

**Caveats.**
- The labels come from two passes using the rubric above. A first judge labeled all passages, and a second
  judge independently labeled an 80-passage sample (95% agreement, Cohen's kappa 0.89)
- The sample is small. There are 25 rows per method and category, so one row moves a cell by 4 points, and the
  per-category rows describe a pattern rather than precise rates.
- Only top-5 passages from three methods were judged. The 17% is the share of retrieved, unannotated passages
  that were relevant, not the share of all unannotated passages in the corpus (which would be far lower).
- The sample uses the user-question phrasing, where BM25 is weakest (0.44 MAP vs 0.62 with keywords), so the
  BM25 vs embedding gap here is not the best case for BM25.
- Some sampled documents are in French or Spanish and were judged from the text.
- The LDA, QL and LLM methods were not part of the inspection.

