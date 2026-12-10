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

## Results and manual inspection

See [results and manual inspection](docs/results.md) for retrieval and detection results, analysis, and the
manual inspection method, rubric, findings, and caveats.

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

- Labels come from two reviewer pass; absence of a point is treated as absence of the clause. The manual
  inspection shows ToS;DR misses relevant passages (18% of judged unannotated top-5 results), so reported
  retrieval precision is a lower bound; the inspection itself is a single-judge pass on 40 documents.
- Manual relevance judgments depend on the reviewer. We addressed this with two reviewers instead of one: 
  a second judge independently labeled an 80-passage sample and agreed with the first on 95% of passages 
  (Cohen's kappa 0.89, see docs/results.md).
- Documents are 2023 crawls; quotes on older text versions fail to align (1 to 5%).
- One embedding model and one small LLM (1.5B), no fine-tuning; LLM results are on a 40-doc-per-category sample.
- LDA hyperparameters were fixed, not tuned; a lambda/mu sweep on a held-out split is a fair next step.
