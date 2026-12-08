# ClauseFinder: Terms of Service Clause Finder

Terms of Service and Privacy Policy documents are long, and the clauses people care about
(mandatory arbitration, automatic renewal, third-party data sharing) are hard to find.
ClauseFinder splits a policy into paragraph-level passages and ranks them for a clause category
or a natural-language question. It compares three retrieval approaches against reviewer
annotations from ToS;DR:

| Method | What it is |
|---|---|
| `regex` | ToS;DR's own `docbot_regex` pattern for the case (keyword baseline, query-independent) |
| `bm25` | BM25 Okapi (k1=1.5, b=0.75), stop words removed, corpus-level IDF |
| `ql` | Query likelihood, unigram language model with Dirichlet smoothing (mu=50) |
| `lda` | Query likelihood with an LDA-smoothed document model (Wei & Croft 2006): 100 topics, lambda=0.7 |
| `embedding` | `all-MiniLM-L6-v2` sentence embeddings, cosine similarity |
| `llm` | Local LLM (`Qwen2.5-1.5B-Instruct`) re-ranks the top 10 embedding candidates; score = P("Yes") to "does this passage state the clause?" |
| `random` | sanity floor |

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
./scripts/download_data.sh                      # ToS;DR raw dump, Zenodo record 15012282 (~290 MB)
.venv/bin/python -m clausefinder.build_dataset  # passages + relevance labels (~10 s)
.venv/bin/python -m clausefinder.lda fit        # 100-topic LDA over all passages (~2 min)
.venv/bin/python -m clausefinder.evaluate       # bm25/ql/lda/embedding/regex x phrasings (~8 min first run)
.venv/bin/python -m clausefinder.evaluate_llm   # LLM re-ranker on a fixed sample (~20 min on Apple MPS)
(cd web && bun install && bun --bun ./node_modules/vite/bin/vite.js build)   # build the UI once
.venv/bin/python server.py                      # UI + API at http://localhost:8600
```

## Interface (Cloudscape)

The UI is a React app built with Amazon's Cloudscape Design System (`web/`), served with a JSON
API by `server.py` (FastAPI). Layout follows the standard Cloudscape console pattern: top navigation,
side navigation, breadcrumbs, flashbar notifications, a help panel, and light/dark mode.

- **Policy** panel (on Find and Scan): pick a ToS;DR corpus document (filterable select), upload an
  HTML/text file, paste text, or fetch a URL.
- **Find a clause**: clause category plus query phrasing, or a free-text question. Choose any of the
  six methods; results show side by side with query terms highlighted, an "Annotated" badge on
  passages ToS;DR reviewers quoted, and each method's rank for the annotated passage.
- **Scan all clauses**: a Cloudscape table flagging Found / Not found per clause and method. Thresholds
  are the F1-optimal cutoffs from the detection evaluation; the LLM uses P(yes) >= 0.5.
- **Evaluation**: retrieval, detection, LLM-sample and annotation-alignment tables.

For frontend development, `cd web && bun --bun ./node_modules/vite/bin/vite.js` serves on :5173 and proxies `/api`
to the server. The earlier Streamlit prototype is kept in `legacy/streamlit_app.py`.

### LLM backend

Default is local (`CLAUSEFINDER_LLM` picks the Hugging Face model; Apache-2.0 Qwen 2.5 1.5B by
default, runs on Apple MPS). An Amazon Bedrock backend is included (`CLAUSEFINDER_LLM_BACKEND=bedrock`,
`CLAUSEFINDER_BEDROCK_MODEL`), but it is **untested**: the AWS role available when this was built
has no `bedrock:InvokeModel` permission.

The CLI does the same for one query (bm25/embedding/regex):
```bash
.venv/bin/python -m clausefinder.search examples/sample_terms.html --category auto_renewal --method all -k 3
```

## Data and labels

- Corpus: documents of the **454 comprehensively reviewed services** (1,305 documents, 123,056
  passages, median 37 words). Use `build_dataset --all-services` to include everything.
- Segmentation (`segment.py`): HTML block tags become paragraph breaks; fragments under 25 words
  merge forward; blocks over 200 words split on sentence boundaries.
- Relevance: each **approved** ToS;DR point for a target case carries a quote. Quotes are raw HTML
  slices, so tags and entities are stripped, the text is normalized, and every passage overlapping
  the quote is marked relevant. 95 to 99% of quotes align per category (`data/processed/alignment_report.csv`).
- Detection labels: positive = document has an aligned annotation; negative = comprehensively
  reviewed service with no point of that case in any status. Services with the case on a different
  document, or only pending/declined points, are excluded as ambiguous.

| Category | ToS;DR case | Regex | Annotated docs |
|---|---|---|---|
| arbitration | 339 You are forced into binding arbitration | yes | 110 |
| class_action_waiver | 117 You waive your right to a class action | yes | 94 |
| auto_renewal | 384 Card charged on a recurring basis | yes | 57 |
| reduced_claim_window | 151 Reduced time period to take legal action | yes | 52 |
| third_party_sharing_operational | 188 Data given to third parties involved in operation | no | 192 |
| third_party_sharing_nonessential | 166 Data shared with non-essential third parties | no | 94 |
| data_from_third_parties | 382 Information gathered about you through third parties | yes | 126 |
| data_transfer_on_sale | 243 Data transferred in bankruptcy / acquisition | yes | 147 |

Query phrasings per category (`config.py`): the ToS;DR case **title**, a user **question**, and **keywords**.
These were written once before running the evaluation and not tuned on results.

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
| bm25 | 200 | 0.105 | 0.250 | 2.4x |
| embedding | 200 | 0.155 | 0.320 | 2.1x |
| regex | 45 | 0.511 | 0.867 | 1.7x |

Of the 313 distinct unannotated passages judged, **53 (17%) were relevant**. By category:

| Category | Unannotated judged | Relevant | Share |
|---|---|---|---|
| third_party_sharing_nonessential | 43 | 13 | 30% |
| class_action_waiver | 38 | 11 | 29% |
| third_party_sharing_operational | 42 | 11 | 26% |
| data_from_third_parties | 45 | 11 | 24% |
| auto_renewal | 34 | 3 | 9% |
| arbitration | 33 | 2 | 6% |
| data_transfer_on_sale | 39 | 2 | 5% |
| reduced_claim_window | 39 | 0 | 0% |

**Analysis.**

1. **Measured precision understates real precision.** Correcting the labels raises every method's precision by
   1.7x to 2.4x, so absolute precision numbers in this README are lower bounds. Embeddings gain slightly less
   than BM25's relative gain but more in absolute terms (+0.165 vs +0.145), and the method ordering
   (regex > embedding > bm25) does not change. Per-category comparisons do shift: BM25 and embedding tie on class action waiver before correction (0.20 each) and BM25 leads after (0.56 vs 0.32), because BM25 retrieves more of the unlabeled restatements.
2. **Missing labels are concentrated where the clause is described in many places.** Third-party sharing, class
   action waiver and data from third parties lose 24% to 30% of their judged passages. Policies restate the same
   waiver in a heading, a summary and an enforceability section, and ToS;DR quotes only one. Arbitration, auto
   renewal, data transfer on sale and reduced claim window lose 0% to 9%: they usually have one distinctive stock sentence that
   reviewers quote. This matches the observation above that the sharing categories look hard for every method
   (MAP 0.23 to 0.39): part of that difficulty is missing labels, not only retrieval error.
3. **Class action waiver shows the largest single effect for BM25** (precision 0.20 to 0.56). BM25 returns the
   adjacent passages that restate the waiver or announce it in a heading, and all of them are correct.
4. **The regex baseline benefits less in relative terms but is not directly comparable.** It returns only passages
   that match its pattern (45 rows, 2 to 17 per category), so its precision measures the passages it returns and says
   nothing about recall.

**Sensitivity.** 18 of the 53 relevant calls were borderline (mostly passages about storing data on hosting
providers, ad-network data collection and information exchange for fraud protection). If all 18 are set to
not relevant, 38 relevant passages are missing and corrected precision becomes 0.210 (bm25), 0.280 (embedding)
and 0.822 (regex): still 1.6x to 2.0x the original, with the same ordering.

**Caveats.**
- The labels come from a single pass by one judge, using the rubric above. There was no second annotator,
  so there is no agreement score. A teammate spot-check of a subset would add one.
- The sample is small. There are 25 rows per method and category, so one row moves a cell by 4 points, and the
  per-category rows describe a pattern rather than precise rates.
- Only top-5 passages from three methods were judged. The 17% is the share of retrieved, unannotated passages
  that were relevant, not the share of all unannotated passages in the corpus (which would be far lower).
- The sample uses the user-question phrasing, where BM25 is weakest (0.44 MAP vs 0.62 with keywords), so the
  BM25 vs embedding gap here is not the best case for BM25.
- Some sampled documents are in French or Spanish and were judged from the text.
- The LDA, QL and LLM methods were not part of the inspection.

## Layout

```
clausefinder/
  config.py         categories, case ids, query phrasings, paths
  segment.py        HTML/text -> passages
  build_dataset.py  passages, qrels, detection labels, alignment report
  retrievers.py     BM25, embeddings, regex
  lda.py            LDA fit + Dirichlet / LDA-smoothed query likelihood
  llm.py            LLM relevance judge (local HF or Bedrock) and re-rank merge
  evaluate_llm.py   sampled LLM evaluation (cached judgments)
  service.py        app layer used by the web API
  metrics.py        P@k, R@k, AP, tie-stable ranking
  evaluate.py       full experiment -> results/
  search.py         CLI prototype
  inspect_sample.py manual-inspection export / scoring
server.py           FastAPI: JSON API + serves web/dist
web/                Cloudscape React UI (Vite, TypeScript)
legacy/             earlier Streamlit prototype
results/            per_query.csv, retrieval_*.csv, detection.csv, doc_scores.parquet, manual_inspection.csv
```

## Limitations

- Labels come from one reviewer pass; absence of a point is treated as absence of the clause. The manual
  inspection shows ToS;DR misses relevant passages (17% of judged unannotated top-5 results), so reported
  retrieval precision is a lower bound; the inspection itself is a single-judge pass on 40 documents.
- Documents are 2023 crawls; quotes on older text versions fail to align (1 to 5%).
- One embedding model and one small LLM (1.5B), no fine-tuning; LLM results are on a 40-doc-per-category sample.
- LDA hyperparameters were fixed, not tuned; a lambda/mu sweep on a held-out split is a fair next step.
