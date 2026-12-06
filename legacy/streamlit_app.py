"""ClauseFinder interactive interface.

    .venv/bin/streamlit run legacy/streamlit_app.py   (superseded by the Cloudscape UI: python server.py)

Load a policy (from the ToS;DR corpus, an upload, pasted text, or a URL), then either
search for one clause / question with BM25, embeddings and the ToS;DR regex side by side,
or scan the policy for every clause category at once.
"""
import html
import pickle
import re
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st

from clausefinder.config import RAW, PROCESSED, RESULTS, CATEGORIES, PHRASINGS, EMBED_MODEL
from clausefinder.metrics import rank
from clausefinder.retrievers import BM25Retriever, RegexRetriever, bm25_score_with_stats, tokenize
from clausefinder.segment import segment

st.set_page_config(page_title="ClauseFinder", layout="wide")

METHOD_LABEL = {"bm25": "BM25 (lexical)", "embedding": "Embeddings (semantic)", "regex": "ToS;DR regex (keyword)"}
PHRASING_LABEL = {"title": "ToS;DR case title", "question": "User question", "keywords": "Keywords"}


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading embedding model ...")
def embed_model():
    from sentence_transformers import SentenceTransformer
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(EMBED_MODEL, device=dev)


@st.cache_resource(show_spinner="Loading corpus BM25 statistics (first run builds them, ~30 s) ...")
def corpus_bm25():
    """Global BM25 index so a single policy is scored with corpus IDF (same scale as the evaluation)."""
    path = PROCESSED / "bm25.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    pp = PROCESSED / "passages.parquet"
    if not pp.exists():
        return None
    bm = BM25Retriever(pd.read_parquet(pp).text.tolist()).bm25
    bm.doc_freqs = None  # only idf/avgdl/k1/b are needed; keeps the pickle small
    pickle.dump(bm, open(path, "wb"))
    return bm


@st.cache_data
def cases():
    return pd.read_csv(RAW / "cases.csv").set_index("id")


@st.cache_data(show_spinner="Loading ToS;DR corpus ...")
def corpus():
    p = PROCESSED / "passages.parquet"
    if not p.exists():
        return None, None, None
    passages = pd.read_parquet(p)
    qrels = pd.read_parquet(PROCESSED / "qrels.parquet")
    docs = pd.read_csv(RAW / "documents.csv", usecols=["id", "name", "url", "service_id"])
    services = pd.read_csv(RAW / "services.csv", usecols=["id", "name"]).rename(columns={"id": "service_id", "name": "service"})
    docs = docs[docs.id.isin(passages.doc_id.unique())].merge(services, on="service_id")
    n_ann = qrels.groupby("doc_id").category.nunique()
    docs["annotated_clauses"] = docs.id.map(n_ann).fillna(0).astype(int)
    docs["label"] = docs.service + " | " + docs.name + "  (" + docs.annotated_clauses.astype(str) + " target clauses annotated)"
    return passages, qrels, docs.sort_values(["service", "name"])


@st.cache_data
def thresholds(mtime=None):
    """Per (category, method, phrasing) score threshold that maximised F1 for clause detection in the evaluation."""
    sp, lp = RESULTS / "doc_scores.parquet", PROCESSED / "doc_labels.parquet"
    if not sp.exists():
        return {}
    s = pd.read_parquet(sp).merge(pd.read_parquet(lp), on=["category", "doc_id"])
    out = {}
    for key, g in s.groupby(["category", "method", "phrasing"]):
        if key[1] == "random":
            continue
        if key[1] == "regex":
            out[key] = 0.5
            continue
        best, best_t = -1, None
        y, x = g.label.values, g.doc_score.values
        for t in np.unique(np.quantile(x, np.linspace(0.5, 0.995, 120))):
            pred = x >= t
            tp = (pred & (y == 1)).sum()
            f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
            if f1 > best:
                best, best_t = f1, float(t)
        out[key] = best_t
    return out


@st.cache_data(show_spinner=False)
def segment_cached(raw: str):
    return segment(raw)


@st.cache_data(show_spinner="Embedding passages ...")
def passage_vectors(passages: tuple):
    return embed_model().encode(list(passages), batch_size=64, normalize_embeddings=True, convert_to_numpy=True)


@st.cache_data(show_spinner="Fetching URL ...")
def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ClauseFinder"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")


# ---------------------------------------------------------------- scoring
def score(method, query, regex, passages):
    if method == "regex":
        return None if not regex else RegexRetriever(list(passages)).score_pattern(regex)
    if method == "bm25":
        bm = corpus_bm25()
        if bm is None:
            return BM25Retriever(list(passages)).score(query)
        return bm25_score_with_stats(bm, query, list(passages))
    q = embed_model().encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    return passage_vectors(tuple(passages)) @ q


def highlight(text, query):
    terms = sorted(set(tokenize(query)), key=len, reverse=True)
    esc = html.escape(text)
    if not terms:
        return esc
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\w*", re.IGNORECASE)
    return pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", esc)


def card(rank_no, pidx, s, text, query, annotated):
    badge = ("<span style='background:#1b7f3b;color:white;padding:1px 6px;border-radius:4px;font-size:0.75em'>"
             "ToS;DR annotated</span>") if annotated else ""
    st.markdown(
        f"<div style='border:1px solid #ddd;border-radius:6px;padding:8px 10px;margin-bottom:8px'>"
        f"<div style='font-size:0.8em;color:#666'>#{rank_no} &middot; passage {pidx} &middot; score {s:.3f} {badge}</div>"
        f"<div style='font-size:0.9em;margin-top:4px'>{highlight(text[:900], query)}{'...' if len(text) > 900 else ''}</div></div>",
        unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar: load a policy
st.sidebar.title("ClauseFinder")
src = st.sidebar.radio("Policy source", ["ToS;DR corpus", "Upload file", "Paste text", "URL"])
passages_df, qrels, docs = corpus()
raw, doc_id = None, None

if src == "ToS;DR corpus":
    if docs is None:
        st.sidebar.error("Corpus not built. Run `python -m clausefinder.build_dataset` first.")
    else:
        only_ann = st.sidebar.checkbox("Only documents with target-clause annotations", value=True)
        pool = docs[docs.annotated_clauses > 0] if only_ann else docs
        choice = st.sidebar.selectbox(f"Document ({len(pool)})", pool.label.tolist())
        row = pool[pool.label == choice].iloc[0]
        doc_id = int(row.id)
        st.sidebar.caption(f"[{row.url}]({row.url})")
elif src == "Upload file":
    f = st.sidebar.file_uploader("HTML or text", type=["html", "htm", "txt", "md"])
    if f:
        raw = f.read().decode("utf-8", errors="replace")
elif src == "Paste text":
    raw = st.sidebar.text_area("Policy text", height=250) or None
else:
    url = st.sidebar.text_input("Policy URL")
    if url:
        try:
            raw = fetch(url)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Could not fetch: {e}")

methods = st.sidebar.multiselect("Methods", list(METHOD_LABEL), default=list(METHOD_LABEL),
                                 format_func=METHOD_LABEL.get)
k = st.sidebar.slider("Passages per method", 1, 15, 5)

if doc_id is not None:
    sub = passages_df[passages_df.doc_id == doc_id].sort_values("pidx")
    passages = tuple(sub.text)
    gold = qrels[qrels.doc_id == doc_id]
else:
    passages = tuple(segment_cached(raw)) if raw else ()
    gold = None

tab_search, tab_scan, tab_eval = st.tabs(["Find a clause", "Scan all clauses", "Evaluation results"])

# ---------------------------------------------------------------- tab 1: search
with tab_search:
    if not passages:
        st.info("Load a policy from the sidebar to start.")
    else:
        st.caption(f"{len(passages)} passages")
        mode = st.radio("Search by", ["Clause category", "Free-text question"], horizontal=True)
        regex, cat = None, None
        if mode == "Clause category":
            c1, c2 = st.columns([2, 1])
            cat = c1.selectbox("Clause", list(CATEGORIES), format_func=lambda c: c.replace("_", " "))
            ph = c2.selectbox("Query phrasing", PHRASINGS, index=1, format_func=PHRASING_LABEL.get)
            case = cases().loc[CATEGORIES[cat]["case_id"]]
            query = {"title": case.title.strip(), **CATEGORIES[cat]}[ph]
            query = st.text_input("Query (editable)", query)
            regex = case.docbot_regex if isinstance(case.docbot_regex, str) else None
            st.caption(f"ToS;DR case {CATEGORIES[cat]['case_id']}: *{case.title.strip()}*"
                       + (f" · regex: `{regex}`" if regex else " · no ToS;DR regex for this case"))
        else:
            query = st.text_input("Question", "Can they sell my personal data?")

        gold_set = set(gold.loc[gold.category == cat, "pidx"]) if (gold is not None and cat) else set()
        if gold is not None and cat:
            st.caption(f"ToS;DR reviewers annotated {len(gold_set)} passage(s) in this document for this clause.")

        cols = st.columns(max(len(methods), 1))
        for col, m in zip(cols, methods):
            with col:
                st.markdown(f"#### {METHOD_LABEL[m]}")
                s = score(m, query, regex, passages)
                if s is None:
                    st.write("Not available: no ToS;DR regex for this query.")
                    continue
                order = rank(s)
                shown = 0
                for i in order[:k]:
                    if m == "regex" and s[i] == 0:
                        break
                    shown += 1
                    card(shown, int(i), float(s[i]), passages[i], query, int(i) in gold_set)
                if not shown:
                    st.write("No passage matches.")
                if gold_set:
                    ranks = [int(np.where(order == g)[0][0]) + 1 for g in sorted(gold_set) if g < len(order)]
                    st.caption(f"Annotated passage rank(s): {ranks}")

        if gold_set:
            with st.expander("Show the ToS;DR-annotated passages"):
                for g in sorted(gold_set):
                    st.markdown(f"**passage {g}**: {passages[g]}")

# ---------------------------------------------------------------- tab 2: scan
with tab_scan:
    if not passages:
        st.info("Load a policy from the sidebar to start.")
    else:
        sp = RESULTS / "doc_scores.parquet"
        th = thresholds(sp.stat().st_mtime if sp.exists() else None)
        ph = st.selectbox("Query phrasing for BM25 / embeddings", PHRASINGS, index=1,
                          format_func=PHRASING_LABEL.get, key="scan_ph")
        if not th:
            st.warning("Run `python -m clausefinder.evaluate` to calibrate detection thresholds; showing raw scores only.")
        else:
            st.caption("A clause is flagged when the best passage score clears the threshold that maximised F1 "
                       "on the comprehensively reviewed ToS;DR documents.")
        rows = []
        for c, cfg in CATEGORIES.items():
            case = cases().loc[cfg["case_id"]]
            q = {"title": case.title.strip(), **cfg}[ph]
            rx = case.docbot_regex if isinstance(case.docbot_regex, str) else None
            r = {"clause": c.replace("_", " ")}
            for m in methods:
                s = score(m, q, rx, passages)
                if s is None:
                    r[METHOD_LABEL[m]] = "n/a"
                    continue
                best = int(np.argmax(s))
                t = th.get((c, m, ph if m != "regex" else "-"))
                flag = "" if t is None else ("FOUND  " if s[best] >= t else "not found  ")
                r[METHOD_LABEL[m]] = f"{flag}{s[best]:.2f} (p{best})"
            if gold is not None:
                r["ToS;DR annotated"] = "yes" if c in set(gold.category) else "no"
            rows.append(r)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption("p# = passage index of the best match; open it in the 'Find a clause' tab.")

# ---------------------------------------------------------------- tab 3: evaluation
with tab_eval:
    macro = RESULTS / "retrieval_overall_macro.csv"
    if not macro.exists():
        st.info("No results yet. Run `python -m clausefinder.evaluate`.")
    else:
        st.subheader("Within-document passage retrieval (macro-averaged over clause categories)")
        st.dataframe(pd.read_csv(macro), use_container_width=True, hide_index=True)
        bc = pd.read_csv(RESULTS / "retrieval_by_category.csv")
        st.subheader("MAP by clause and method")
        piv = bc.assign(run=bc.method + " / " + bc.phrasing).pivot(index="category", columns="run", values="AP")
        st.dataframe(piv.style.background_gradient(axis=1, cmap="Greens"), use_container_width=True)
        st.subheader("Clause detection (document has the clause vs. not)")
        det = pd.read_csv(RESULTS / "detection.csv")
        st.dataframe(det, use_container_width=True, hide_index=True)
        ar = PROCESSED / "alignment_report.csv"
        if ar.exists():
            st.subheader("Annotation alignment")
            st.dataframe(pd.read_csv(ar), use_container_width=True, hide_index=True)
