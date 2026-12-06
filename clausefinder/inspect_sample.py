"""Manual inspection of missing annotations.

export: for a sample of annotated documents per category, write each method's top-k passages
        to a CSV. Rows already judged relevant by ToS;DR are pre-filled; reviewers fill
        `manual_relevant` (1/0) for the rest.
score:  read the filled CSV back and report precision@k with original vs. corrected labels,
        plus how many relevant passages the original annotations missed.

  python -m clausefinder.inspect_sample export --per-category 5 -k 5
  python -m clausefinder.inspect_sample score results/manual_inspection.csv
"""
import argparse
import pandas as pd

from .config import PROCESSED, RESULTS, CATEGORIES, EMBED_MODEL, RAW
from .metrics import rank
from .retrievers import BM25Retriever, EmbeddingRetriever, RegexRetriever
from .evaluate import queries_for


def export(per_category, k, phrasing, seed):
    passages = pd.read_parquet(PROCESSED / "passages.parquet")
    qrels = pd.read_parquet(PROCESSED / "qrels.parquet")
    cases = pd.read_csv(RAW / "cases.csv")
    texts = passages.text.tolist()
    bm25 = BM25Retriever(texts)
    emb = EmbeddingRetriever(texts, EMBED_MODEL, PROCESSED / "embeddings_minilm.npy")
    rx = RegexRetriever(texts)
    groups = passages.groupby("doc_id").indices
    rows = []
    for cat in CATEGORIES:
        q, regex = queries_for(cat, cases)
        rel = qrels[qrels.category == cat]
        docs = rel.doc_id.drop_duplicates().sample(min(per_category, rel.doc_id.nunique()), random_state=seed)
        relset = set(zip(rel.doc_id, rel.pidx))
        runs = {"bm25": bm25.score(q[phrasing]), "embedding": emb.score(q[phrasing])}
        if regex:
            runs["regex"] = rx.score_pattern(regex)
        for d in docs:
            idx = groups[d]
            for m, s in runs.items():
                for r, j in enumerate(rank(s[idx])[:k], start=1):
                    row = idx[j]
                    p = int(passages.pidx.values[row])
                    if m == "regex" and s[row] == 0:
                        break
                    orig = int((d, p) in relset)
                    rows.append({"category": cat, "doc_id": d, "method": m, "rank": r, "pidx": p,
                                 "original_relevant": orig, "manual_relevant": orig if orig else "",
                                 "text": texts[row]})
    out = pd.DataFrame(rows)
    path = RESULTS / "manual_inspection.csv"
    out.to_csv(path, index=False)
    todo = (out.original_relevant == 0).sum()
    print(f"wrote {len(out)} rows to {path}; {todo} need a manual judgment (manual_relevant = 1 or 0)")


def score(path):
    df = pd.read_csv(path)
    missing = df.manual_relevant.isna().sum()
    if missing:
        print(f"warning: {missing} rows still unjudged; treating them as not relevant")
    df["manual_relevant"] = df.manual_relevant.fillna(0).astype(int)
    df["corrected"] = df[["original_relevant", "manual_relevant"]].max(axis=1)
    summ = df.groupby(["method"]).agg(P_original=("original_relevant", "mean"),
                                      P_corrected=("corrected", "mean"), rows=("rank", "size")).round(3)
    print(summ.to_string())
    uniq = df.drop_duplicates(["category", "doc_id", "pidx"])
    found = uniq[(uniq.original_relevant == 0) & (uniq.manual_relevant == 1)]
    print(f"\nrelevant passages missing from ToS;DR annotations: {len(found)} "
          f"(of {len(uniq[uniq.original_relevant == 0])} unannotated passages judged)")
    print(found.groupby("category").size().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--per-category", type=int, default=5)
    e.add_argument("-k", type=int, default=5)
    e.add_argument("--phrasing", default="question", choices=["title", "question", "keywords"])
    e.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.per_category, a.k, a.phrasing, a.seed)
    else:
        score(a.path)
