"""Run all retrievers x phrasings x categories and write results/.

Two evaluations:
Methods: bm25, ql (Dirichlet query likelihood), lda (LDA-smoothed query likelihood),
embedding, regex, random. The LLM re-ranker is evaluated separately on a sample (evaluate_llm.py).

  1. Within-document passage retrieval: for every document annotated with the clause,
     rank that document's passages. Precision@k, Recall@k, Average Precision (MAP when averaged).
  2. Clause detection: score each document by its best passage and ask whether that
     separates documents with the clause (annotated) from documents without it
     (comprehensively reviewed service, no point for this case). ROC-AUC and AP.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

from .config import RAW, PROCESSED, RESULTS, CATEGORIES, PHRASINGS, KS, EMBED_MODEL
from .metrics import precision_at_k, recall_at_k, average_precision, rank
from .retrievers import BM25Retriever, EmbeddingRetriever, RegexRetriever


class _Fixed:
    """Bind a mixing weight to the shared LDA index (ql = lam 1.0, lda = lam 0.7)."""

    def __init__(self, r, lam):
        self.r, self.lam = r, lam

    def score(self, q):
        return self.r.idx.score(q, self.lam, self.r.mu)


def queries_for(cat, cases):
    cfg = CATEGORIES[cat]
    row = cases.loc[cases.id == cfg["case_id"]].iloc[0]
    q = {"title": row.title.strip(), "question": cfg["question"], "keywords": cfg["keywords"]}
    regex = row.docbot_regex if isinstance(row.docbot_regex, str) else None
    return q, regex


def main(methods):
    RESULTS.mkdir(parents=True, exist_ok=True)
    passages = pd.read_parquet(PROCESSED / "passages.parquet")
    qrels = pd.read_parquet(PROCESSED / "qrels.parquet")
    doc_labels = pd.read_parquet(PROCESSED / "doc_labels.parquet")
    cases = pd.read_csv(RAW / "cases.csv")
    texts = passages.text.tolist()

    retrievers = {}
    if "bm25" in methods:
        print("building BM25 index ...")
        retrievers["bm25"] = BM25Retriever(texts)
    if "embedding" in methods:
        print("encoding passages (cached after first run) ...")
        retrievers["embedding"] = EmbeddingRetriever(texts, EMBED_MODEL, PROCESSED / "embeddings_minilm.npy")
    if "ql" in methods or "lda" in methods:
        from .lda import LDARetriever
        print("loading LDA model ...")
        lda = LDARetriever(texts)
        if "ql" in methods:
            retrievers["ql"] = _Fixed(lda, lam=1.0)
        if "lda" in methods:
            retrievers["lda"] = _Fixed(lda, lam=0.7)
    rx = RegexRetriever(texts) if "regex" in methods else None
    rng = np.random.default_rng(0)

    doc_groups = passages.groupby("doc_id").indices  # doc_id -> row positions (in pidx order)
    per_query, detection, scores_out = [], [], []

    for cat in CATEGORIES:
        qtexts, regex = queries_for(cat, cases)
        rel = qrels[qrels.category == cat]
        rel_by_doc = rel.groupby("doc_id").pidx.apply(set).to_dict()
        labels = doc_labels[doc_labels.category == cat]

        runs = []  # (method, phrasing, scores over all passages)
        for m, r in retrievers.items():
            for ph in PHRASINGS:
                runs.append((m, ph, r.score(qtexts[ph])))
        if rx is not None and regex:
            runs.append(("regex", "-", rx.score_pattern(regex)))
        if "random" in methods:
            runs.append(("random", "-", rng.random(len(texts)).astype(np.float32)))

        for m, ph, s in runs:
            # 1. within-document passage retrieval
            for doc_id, relset in rel_by_doc.items():
                idx = doc_groups[doc_id]
                order = rank(s[idx])
                pidx = passages.pidx.values[idx][order]
                ranked_rel = np.array([1 if p in relset else 0 for p in pidx])
                row = {"category": cat, "method": m, "phrasing": ph, "doc_id": doc_id,
                       "n_passages": len(idx), "n_rel": len(relset),
                       "AP": average_precision(ranked_rel, len(relset)),
                       "first_rel_rank": int(np.argmax(ranked_rel)) + 1}
                for k in KS:
                    row[f"P@{k}"] = precision_at_k(ranked_rel, k)
                    row[f"R@{k}"] = recall_at_k(ranked_rel, k, len(relset))
                per_query.append(row)
            # 2. document-level clause detection
            doc_score = {d: float(s[doc_groups[d]].max()) for d in labels.doc_id}
            y = labels.label.values
            x = np.array([doc_score[d] for d in labels.doc_id])
            det = {"category": cat, "method": m, "phrasing": ph, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                   "ROC_AUC": roc_auc_score(y, x), "AP": average_precision_score(y, x)}
            if m == "regex":
                p, r_, f, _ = precision_recall_fscore_support(y, (x > 0).astype(int), average="binary", zero_division=0)
                det.update({"bin_precision": p, "bin_recall": r_, "bin_F1": f})
            detection.append(det)
            scores_out.extend((cat, m, ph, d, v) for d, v in doc_score.items())
        print(f"{cat}: {len(rel_by_doc)} annotated docs, {len(labels)} labelled docs, regex={'yes' if regex else 'no'}")

    pq = pd.DataFrame(per_query)
    pq.to_csv(RESULTS / "per_query.csv", index=False)
    cols = ["AP"] + [f"P@{k}" for k in KS] + [f"R@{k}" for k in KS]
    by_cat = pq.groupby(["category", "method", "phrasing"])[cols].mean().round(3)
    by_cat.to_csv(RESULTS / "retrieval_by_category.csv")
    overall = pq.groupby(["method", "phrasing"])[cols].mean().round(3).rename(columns={"AP": "MAP"})
    # macro over categories so large categories do not dominate
    macro = pq.groupby(["method", "phrasing", "category"])[cols].mean().groupby(["method", "phrasing"]).mean().round(3).rename(columns={"AP": "MAP"})
    overall.to_csv(RESULTS / "retrieval_overall_micro.csv")
    macro.to_csv(RESULTS / "retrieval_overall_macro.csv")
    det = pd.DataFrame(detection).round(3)
    det.to_csv(RESULTS / "detection.csv", index=False)
    pd.DataFrame(scores_out, columns=["category", "method", "phrasing", "doc_id", "doc_score"]).to_parquet(
        RESULTS / "doc_scores.parquet", index=False)

    print("\n== Within-document retrieval, macro-averaged over categories ==")
    print(macro.to_string())
    print("\n== Clause detection (mean over categories) ==")
    print(det.groupby(["method", "phrasing"])[["ROC_AUC", "AP"]].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["bm25", "ql", "lda", "embedding", "regex", "random"],
                    choices=["bm25", "ql", "lda", "embedding", "regex", "random"])
    main(ap.parse_args().methods)
