"""Evaluate the LLM re-ranker on a fixed sample (an LLM call per passage is too slow for the full corpus).

Within-document retrieval: up to --pos annotated docs per category; the LLM re-ranks the
top --cands embedding candidates. Embedding-only ranking is scored on the same docs.
Detection: those positives plus --neg sampled negative docs per category; the document
score is the max LLM score over the top 3 embedding candidates.

LLM judgments are cached in data/processed/llm_cache.parquet, so reruns resume.

    python -m clausefinder.evaluate_llm --pos 40 --neg 100 --cands 10
"""
import argparse
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from .config import RAW, PROCESSED, RESULTS, CATEGORIES, KS, EMBED_MODEL
from .evaluate import queries_for
from .llm import make_judge, rerank_scores
from .metrics import precision_at_k, recall_at_k, average_precision, rank
from .retrievers import EmbeddingRetriever

CACHE = PROCESSED / "llm_cache.parquet"


def main(pos, neg, cands, phrasing, seed):
    passages = pd.read_parquet(PROCESSED / "passages.parquet")
    qrels = pd.read_parquet(PROCESSED / "qrels.parquet")
    labels = pd.read_parquet(PROCESSED / "doc_labels.parquet")
    cases = pd.read_csv(RAW / "cases.csv")
    texts = passages.text.tolist()
    emb = EmbeddingRetriever(texts, EMBED_MODEL, PROCESSED / "embeddings_minilm.npy")
    judge = make_judge()
    groups = passages.groupby("doc_id").indices
    cache = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["category", "phrasing", "row", "p_yes"])
    seen = {(r.category, r.phrasing, int(r.row)): float(r.p_yes) for r in cache.itertuples()}
    new = []

    def llm_scores(cat, query, rows):
        todo = [r for r in rows if (cat, phrasing, int(r)) not in seen]
        if todo:
            s = judge.score(query, [texts[r] for r in todo])
            for r, v in zip(todo, s):
                seen[(cat, phrasing, int(r))] = float(v)
                new.append((cat, phrasing, int(r), float(v)))
        return np.array([seen[(cat, phrasing, int(r))] for r in rows], dtype=np.float32)

    per_query, det_rows = [], []
    t0 = time.time()
    for cat in CATEGORIES:
        q = queries_for(cat, cases)[0][phrasing]
        s_emb = emb.score(q)
        lab = labels[labels.category == cat]
        P = lab[lab.label == 1].doc_id.sample(min(pos, (lab.label == 1).sum()), random_state=seed).tolist()
        N = lab[lab.label == 0].doc_id.sample(min(neg, (lab.label == 0).sum()), random_state=seed).tolist()
        rel = qrels[qrels.category == cat].groupby("doc_id").pidx.apply(set).to_dict()

        for d in P:
            idx = groups[d]
            fs = s_emb[idx]
            cand = rank(fs)[:cands]
            final = rerank_scores(fs, llm_scores(cat, q, idx[cand]), cand)
            for m, sc in (("embedding", fs), ("llm", final)):
                order = rank(sc)
                rr = np.array([1 if p in rel[d] else 0 for p in passages.pidx.values[idx][order]])
                row = {"category": cat, "method": m, "doc_id": d, "n_rel": len(rel[d]),
                       "AP": average_precision(rr, len(rel[d]))}
                for k in KS:
                    row[f"P@{k}"] = precision_at_k(rr, k)
                    row[f"R@{k}"] = recall_at_k(rr, k, len(rel[d]))
                per_query.append(row)

        for d, y in [(d, 1) for d in P] + [(d, 0) for d in N]:
            idx = groups[d]
            fs = s_emb[idx]
            cand = rank(fs)[:3]
            det_rows.append({"category": cat, "doc_id": d, "label": y, "embedding": float(fs.max()),
                             "llm": float(llm_scores(cat, q, idx[cand]).max())})
        print(f"{cat}: {len(P)} pos / {len(N)} neg docs, {len(new)} new LLM calls so far, {time.time()-t0:.0f}s", flush=True)
        if new:
            pd.concat([cache, pd.DataFrame(new, columns=cache.columns)]).to_parquet(CACHE, index=False)

    pq = pd.DataFrame(per_query)
    pq.to_csv(RESULTS / "llm_per_query.csv", index=False)
    cols = ["AP"] + [f"P@{k}" for k in KS] + [f"R@{k}" for k in KS]
    macro = pq.groupby(["method", "category"])[cols].mean().groupby("method").mean().round(3).rename(columns={"AP": "MAP"})
    macro.to_csv(RESULTS / "llm_retrieval.csv")
    pq.groupby(["category", "method"])[cols].mean().round(3).to_csv(RESULTS / "llm_retrieval_by_category.csv")
    dr = pd.DataFrame(det_rows)
    det = []
    for cat, g in dr.groupby("category"):
        for m in ("embedding", "llm"):
            pred = (g[m] >= 0.5).astype(int) if m == "llm" else None
            row = {"category": cat, "method": m, "n_pos": int(g.label.sum()), "n_neg": int((1 - g.label).sum()),
                   "ROC_AUC": roc_auc_score(g.label, g[m]), "AP": average_precision_score(g.label, g[m])}
            if pred is not None:
                tp = int(((pred == 1) & (g.label == 1)).sum())
                row.update({"bin_precision": tp / max(pred.sum(), 1), "bin_recall": tp / max(g.label.sum(), 1)})
            det.append(row)
    det = pd.DataFrame(det).round(3)
    det.to_csv(RESULTS / "llm_detection.csv", index=False)
    print(f"\nLLM: {getattr(judge, 'model_name', '?')}, re-ranking top {cands} embedding candidates, phrasing={phrasing}")
    print("\n== Within-document retrieval on the LLM sample (macro over categories) ==")
    print(macro.to_string())
    print("\n== Detection on the LLM sample ==")
    print(det.groupby("method")[["ROC_AUC", "AP"]].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=40)
    ap.add_argument("--neg", type=int, default=100)
    ap.add_argument("--cands", type=int, default=10)
    ap.add_argument("--phrasing", default="question", choices=["title", "question", "keywords"])
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    main(a.pos, a.neg, a.cands, a.phrasing, a.seed)
