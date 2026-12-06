"""Build the passage corpus and relevance labels from the raw ToS;DR dump.

Outputs (data/processed/):
  passages.parquet  one row per passage: doc_id, service_id, pidx, text
  qrels.parquet     one row per (category, doc_id, pidx) judged relevant
  doc_labels.parquet  per (category, doc_id): label 1 (clause present), 0 (absent), with reason
  alignment_report.csv  how many reviewer quotes we could locate in the passages
"""
import argparse
import html
import re
import pandas as pd
from tqdm import tqdm

from .config import RAW, PROCESSED, CATEGORIES
from .segment import segment, normalize


def load_raw():
    docs = pd.read_csv(RAW / "documents.csv", usecols=["id", "name", "url", "text", "service_id", "status"])
    points = pd.read_csv(RAW / "points.csv")
    services = pd.read_csv(RAW / "services.csv")
    cases = pd.read_csv(RAW / "cases.csv")
    return docs, points, services, cases


_TAG = re.compile(r"<[^>]*>")


def clean_quote(quote: str) -> str:
    """ToS;DR quotes are raw slices of the stored HTML: strip tags (including cut-off ones) and entities."""
    q = _TAG.sub(" ", str(quote))
    q = re.sub(r"^[^<]*?>", " ", q) if ">" in q.split("<")[0][:20] else q  # tag cut off at the start
    q = re.sub(r"<[^>]*$", " ", q)                                         # tag cut off at the end
    return normalize(html.unescape(q))


def align_quote(quote: str, spans, norm_full: str):
    """Return passage indices whose normalized span overlaps the normalized quote."""
    q = clean_quote(quote)
    if len(q) < 15:
        return []
    start = norm_full.find(q)
    if start < 0:
        # fall back to the leading 80 normalized chars (quotes are sometimes truncated or edited at the tail)
        head = q[:80]
        start = norm_full.find(head) if len(head) >= 40 else -1
        if start < 0:
            return []
        end = start + len(head)
    else:
        end = start + len(q)
    return [i for i, (s, e) in enumerate(spans) if s < end and e > start]


def main(all_services: bool = False):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    docs, points, services, cases = load_raw()

    comp = set(services.loc[services.is_comprehensively_reviewed == True, "id"])
    docs = docs[docs.status.isna() & docs.text.fillna("").str.len().gt(500)]
    if not all_services:
        docs = docs[docs.service_id.isin(comp)]
    print(f"documents in corpus: {len(docs)} (comprehensively reviewed only: {not all_services})")

    rows, doc_index = [], {}
    for d in tqdm(docs.itertuples(), total=len(docs), desc="segmenting"):
        ps = segment(d.text)
        if not ps:
            continue
        spans, pos, norm_parts = [], 0, []
        for p in ps:
            n = normalize(p)
            spans.append((pos, pos + len(n)))
            norm_parts.append(n)
            pos += len(n) + 1
        doc_index[d.id] = (spans, " ".join(norm_parts))
        for i, p in enumerate(ps):
            rows.append((d.id, d.service_id, i, p))
    passages = pd.DataFrame(rows, columns=["doc_id", "service_id", "pidx", "text"])
    passages.to_parquet(PROCESSED / "passages.parquet", index=False)
    print(f"passages: {len(passages)}  (mean {len(passages)/max(len(doc_index),1):.1f} per doc)")

    case_to_cat = {v["case_id"]: k for k, v in CATEGORIES.items()}
    tp = points[points.case_id.isin(case_to_cat)].copy()
    tp["category"] = tp.case_id.map(case_to_cat)

    qrels, report = [], []
    approved = tp[(tp.status == "approved") & tp.quote_text.notna() & tp.document_id.isin(doc_index)]
    for r in approved.itertuples():
        spans, norm_full = doc_index[r.document_id]
        hits = align_quote(r.quote_text, spans, norm_full)
        report.append((r.category, r.id, r.document_id, len(hits) > 0))
        for h in hits:
            qrels.append((r.category, int(r.document_id), h, r.id))
    qrels = pd.DataFrame(qrels, columns=["category", "doc_id", "pidx", "point_id"]).drop_duplicates(["category", "doc_id", "pidx"])
    qrels.to_parquet(PROCESSED / "qrels.parquet", index=False)
    rep = pd.DataFrame(report, columns=["category", "point_id", "doc_id", "aligned"])
    summary = rep.groupby("category").aligned.agg(["count", "sum", "mean"]).rename(
        columns={"count": "approved_quotes", "sum": "aligned", "mean": "align_rate"})
    summary.to_csv(PROCESSED / "alignment_report.csv")
    print(summary)

    # Document-level labels for clause detection.
    # positive: doc has >=1 aligned relevant passage.
    # negative: the service (comprehensively reviewed) has NO point of this case in any status.
    # excluded: service has the case on another doc, or only pending/declined points (ambiguous).
    labels = []
    doc_service = passages.drop_duplicates("doc_id").set_index("doc_id").service_id
    for cat, cfg in CATEGORIES.items():
        pos_docs = set(qrels.loc[qrels.category == cat, "doc_id"])
        touched_services = set(tp.loc[tp.category == cat, "service_id"])
        for doc_id, sid in doc_service.items():
            if doc_id in pos_docs:
                labels.append((cat, doc_id, 1, "annotated"))
            elif sid not in touched_services:
                labels.append((cat, doc_id, 0, "no_point_for_service"))
    labels = pd.DataFrame(labels, columns=["category", "doc_id", "label", "reason"])
    labels.to_parquet(PROCESSED / "doc_labels.parquet", index=False)
    print(labels.groupby(["category", "label"]).size().unstack())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-services", action="store_true",
                    help="include services that are not comprehensively reviewed")
    main(**vars(ap.parse_args()))
