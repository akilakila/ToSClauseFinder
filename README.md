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
   7th and 10th; the LLM moves it to 3rd. Measured precision understates real precision.

## Manual inspection (to do)

`results/manual_inspection.csv` has the top-5 passages from each method for 5 sampled annotated
documents per category (445 rows). 75 are pre-marked relevant from ToS;DR; **370 need a 1/0 judgment** in
`manual_relevant`. Then:
```bash
.venv/bin/python -m clausefinder.inspect_sample score results/manual_inspection.csv
```
reports precision with original vs corrected labels and how many relevant passages the annotations missed.

## Retriever Validation

`verification.py` summarizes manual relevance judgments for the sample document queries in
`verification_config.py`. It does not run the retrievers; inspect each retriever's top-five
passages in the UI and record one overall verdict for that query/retriever pair.

From the project root, run:

```bash
.venv/bin/python verification.py
```

Edit `BASELINE_JUDGMENTS` in `verification_config.py` to record judgments:

- `correct`: a useful relevant passage is ranked well.
- `partial`: some relevant evidence is present, but weak or ranked poorly.
- `wrong`: no useful relevant passage is returned.

Every `partial` or `wrong` judgment needs a cause from `CAUSES`; when using `other`, also
provide a note. `not_applicable` is not a valid verdict. Unfilled judgments (`None`) are
omitted from score calculations.

The script writes results under `results/verification/`: `manual_judgments.csv`,
`retriever_summary.csv`, `retriever_performance.png` (query-by-query and mean scores), and
`retriever_error_causes.png` (causes for partial and wrong results). If no judgments have
been entered, it writes the judgment CSV template and prints a reminder; the charts are
generated after at least one rating is entered.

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

- Labels come from one reviewer pass; absence of a point is treated as absence of the clause.
- Documents are 2023 crawls; quotes on older text versions fail to align (1 to 5%).
- One embedding model and one small LLM (1.5B), no fine-tuning; LLM results are on a 40-doc-per-category sample.
- LDA hyperparameters were fixed, not tuned; a lambda/mu sweep on a held-out split is a fair next step.
