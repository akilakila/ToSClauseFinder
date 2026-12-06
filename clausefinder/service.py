"""Application layer shared by the web API: loads models once, holds loaded policies, runs search and scan."""
import hashlib
import pickle
import threading
import urllib.request

import numpy as np
import pandas as pd

from .config import RAW, PROCESSED, RESULTS, CATEGORIES, PHRASINGS, EMBED_MODEL
from .metrics import rank
from .retrievers import BM25Retriever, RegexRetriever, bm25_score_with_stats, tokenize
from .segment import segment

METHODS = {
    "bm25": "BM25",
    "ql": "Query likelihood",
    "lda": "LDA query likelihood",
    "embedding": "Embeddings",
    "regex": "ToS;DR regex",
    "llm": "LLM re-ranker",
}
METHOD_DESC = {
    "bm25": "Lexical BM25 Okapi with corpus IDF.",
    "ql": "Dirichlet-smoothed query likelihood (unigram language model).",
    "lda": "Query likelihood with an LDA topic model mixed into the document model (Wei & Croft 2006).",
    "embedding": "all-MiniLM-L6-v2 sentence embeddings, cosine similarity.",
    "regex": "ToS;DR docbot regex for the case. Binary, ignores query wording.",
    "llm": "Local LLM judges the top embedding candidates; score = P(Yes).",
}
PHRASING_LABEL = {"title": "ToS;DR case title", "question": "User question", "keywords": "Keywords"}
LLM_CANDIDATES = 10


class Service:
    def __init__(self):
        self._lock = threading.Lock()
        self._embed = self._bm25 = self._lda = self._judge = None
        self.cases = pd.read_csv(RAW / "cases.csv").set_index("id")
        self.passages = pd.read_parquet(PROCESSED / "passages.parquet")
        self.qrels = pd.read_parquet(PROCESSED / "qrels.parquet")
        self.groups = self.passages.groupby("doc_id").indices
        vec_path = PROCESSED / "embeddings_minilm.npy"
        self.corpus_vecs = np.load(vec_path, mmap_mode="r") if vec_path.exists() else None
        theta_path = PROCESSED / "lda_theta.npy"
        self.corpus_theta = np.load(theta_path, mmap_mode="r") if theta_path.exists() else None
        docs = pd.read_csv(RAW / "documents.csv", usecols=["id", "name", "url", "service_id"])
        svc = pd.read_csv(RAW / "services.csv", usecols=["id", "name"]).rename(columns={"id": "service_id", "name": "service"})
        docs = docs[docs.id.isin(self.groups.keys())].merge(svc, on="service_id")
        ann = self.qrels.groupby("doc_id").category.apply(lambda s: sorted(set(s)))
        docs["annotated"] = docs.id.map(ann).apply(lambda v: v if isinstance(v, list) else [])
        self.docs = docs.sort_values(["service", "name"]).reset_index(drop=True)
        self.loaded: dict[str, dict] = {}
        self._thresholds = None

    # ------------------------------------------------------------ lazy models
    def embed_model(self):
        with self._lock:
            if self._embed is None:
                import torch
                from sentence_transformers import SentenceTransformer
                dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
                self._embed = SentenceTransformer(EMBED_MODEL, device=dev)
        return self._embed

    def bm25(self):
        with self._lock:
            if self._bm25 is None:
                path = PROCESSED / "bm25.pkl"
                if path.exists():
                    self._bm25 = pickle.load(open(path, "rb"))
                else:
                    bm = BM25Retriever(self.passages.text.tolist()).bm25
                    bm.doc_freqs = None
                    pickle.dump(bm, open(path, "wb"))
                    self._bm25 = bm
        return self._bm25

    def lda_model(self):
        with self._lock:
            if self._lda is None:
                from .lda import LDAModel
                self._lda = LDAModel()
        return self._lda

    def judge(self):
        with self._lock:
            if self._judge is None:
                from .llm import make_judge
                self._judge = make_judge()
        return self._judge

    # ------------------------------------------------------------ catalog
    def meta(self):
        cats = []
        for c, cfg in CATEGORIES.items():
            case = self.cases.loc[cfg["case_id"]]
            rx = case.docbot_regex if isinstance(case.docbot_regex, str) else None
            cats.append({"id": c, "label": c.replace("_", " ").capitalize(), "case_id": cfg["case_id"],
                         "case_title": case.title.strip(), "question": cfg["question"], "keywords": cfg["keywords"],
                         "regex": rx})
        return {"categories": cats,
                "methods": [{"id": m, "label": l, "description": METHOD_DESC[m]} for m, l in METHODS.items()],
                "phrasings": [{"id": p, "label": PHRASING_LABEL[p]} for p in PHRASINGS],
                "llm_model": __import__("clausefinder.llm", fromlist=["LOCAL_MODEL"]).LOCAL_MODEL}

    def corpus_docs(self):
        return [{"doc_id": int(r.id), "service": r.service, "name": r.name, "url": r.url,
                 "annotated": r.annotated} for r in self.docs.itertuples()]

    # ------------------------------------------------------------ loading
    def load_corpus(self, doc_id: int):
        key = f"tosdr:{doc_id}"
        if key not in self.loaded:
            r = self.docs[self.docs.id == doc_id].iloc[0]
            rows = self.groups[doc_id]
            sub = self.passages.iloc[rows]
            gold = self.qrels[self.qrels.doc_id == doc_id].groupby("category").pidx.apply(lambda s: sorted(map(int, s))).to_dict()
            self.loaded[key] = {"key": key, "title": f"{r['service']} | {r['name']}", "url": r.url, "source": "corpus",
                                "passages": sub.text.tolist(), "rows": rows, "gold": gold}
        return self._summary(self.loaded[key])

    def load_text(self, raw: str, title: str, source: str, url: str = None):
        passages = segment(raw)
        if not passages:
            raise ValueError("No text found in this policy.")
        key = "user:" + hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:12]
        self.loaded[key] = {"key": key, "title": title or "Untitled policy", "url": url, "source": source,
                            "passages": passages, "rows": None, "gold": None}
        return self._summary(self.loaded[key])

    def load_url(self, url: str):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ClauseFinder"})
        raw = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="replace")
        return self.load_text(raw, url, "url", url)

    def _summary(self, d):
        return {"key": d["key"], "title": d["title"], "url": d["url"], "source": d["source"],
                "n_passages": len(d["passages"]), "annotated": sorted(d["gold"]) if d["gold"] else []}

    def doc(self, key):
        if key not in self.loaded:
            if key.startswith("tosdr:"):
                self.load_corpus(int(key.split(":")[1]))
            else:
                raise KeyError("Policy not loaded; load it again.")
        return self.loaded[key]

    # ------------------------------------------------------------ scoring
    def _vecs(self, d):
        if d["rows"] is not None and self.corpus_vecs is not None:
            return np.asarray(self.corpus_vecs[d["rows"]])
        if "vecs" not in d:
            d["vecs"] = self.embed_model().encode(d["passages"], batch_size=64, normalize_embeddings=True,
                                                  convert_to_numpy=True)
        return d["vecs"]

    def _lda_index(self, d):
        if "lda" not in d:
            theta = np.asarray(self.corpus_theta[d["rows"]]) if (d["rows"] is not None and self.corpus_theta is not None) else None
            d["lda"] = self.lda_model().index(d["passages"], theta)
        return d["lda"]

    def score(self, d, method, query, regex, category=None):
        ps = d["passages"]
        if method == "regex":
            return None if not regex else RegexRetriever(ps).score_pattern(regex)
        if method == "bm25":
            return bm25_score_with_stats(self.bm25(), query, ps)
        if method in ("ql", "lda"):
            return self._lda_index(d).score(query, 1.0 if method == "ql" else 0.7)
        q = self.embed_model().encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        emb = self._vecs(d) @ q
        if method == "embedding":
            return emb
        from .llm import rerank_scores
        cand = rank(emb)[:LLM_CANDIDATES]
        cache = d.setdefault("llm_cache", {})
        todo = [int(i) for i in cand if (query, int(i)) not in cache]
        if todo:
            for i, v in zip(todo, self.judge().score(query, [ps[i] for i in todo])):
                cache[(query, i)] = float(v)
        return rerank_scores(emb, np.array([cache[(query, int(i))] for i in cand]), cand)

    def resolve_query(self, category, phrasing, query):
        regex = None
        if category:
            cfg = CATEGORIES[category]
            case = self.cases.loc[cfg["case_id"]]
            regex = case.docbot_regex if isinstance(case.docbot_regex, str) else None
            if not query:
                query = {"title": case.title.strip(), **cfg}[phrasing or "question"]
        return query, regex

    def search(self, key, methods, k=5, category=None, phrasing="question", query=None):
        d = self.doc(key)
        query, regex = self.resolve_query(category, phrasing, query)
        gold = set(d["gold"].get(category, [])) if (d["gold"] and category) else set()
        out = []
        for m in methods:
            s = self.score(d, m, query, regex, category)
            if s is None:
                out.append({"method": m, "available": False, "hits": [], "annotated_ranks": []})
                continue
            order = rank(s)
            hits = []
            for i in order[:k]:
                if m == "regex" and s[i] == 0:
                    break
                display = float(s[i]) - 1.0 if (m == "llm" and s[i] >= 1.0) else float(s[i])
                hits.append({"pidx": int(i), "score": round(display, 4), "text": d["passages"][i],
                             "annotated": int(i) in gold, "llm_judged": bool(m == "llm" and s[i] >= 1.0)})
            pos = {int(p): r + 1 for r, p in enumerate(order)}
            out.append({"method": m, "available": True, "hits": hits,
                        "annotated_ranks": [pos[g] for g in sorted(gold) if g in pos]})
        return {"query": query, "terms": sorted(set(tokenize(query))), "regex": regex,
                "annotated": sorted(gold), "results": out}

    # ------------------------------------------------------------ scan
    def thresholds(self):
        if self._thresholds is None:
            th = {}
            sp, lp = RESULTS / "doc_scores.parquet", PROCESSED / "doc_labels.parquet"
            if sp.exists():
                s = pd.read_parquet(sp).merge(pd.read_parquet(lp), on=["category", "doc_id"])
                for key, g in s.groupby(["category", "method", "phrasing"]):
                    if key[1] == "random":
                        continue
                    if key[1] == "regex":
                        th[key] = 0.5
                        continue
                    y, x = g.label.values, g.doc_score.values
                    best, best_t = -1, None
                    for t in np.unique(np.quantile(x, np.linspace(0.5, 0.995, 120))):
                        pred = x >= t
                        f1 = 2 * (pred & (y == 1)).sum() / max(pred.sum() + y.sum(), 1)
                        if f1 > best:
                            best, best_t = f1, float(t)
                    th[key] = best_t
            for c in CATEGORIES:  # LLM: P(Yes) >= 0.5 on its best candidate
                for p in PHRASINGS:
                    th[(c, "llm", p)] = 1.5
            self._thresholds = th
        return self._thresholds

    def scan(self, key, methods, phrasing="question"):
        d = self.doc(key)
        th = self.thresholds()
        rows = []
        for c in CATEGORIES:
            query, regex = self.resolve_query(c, phrasing, None)
            row = {"category": c, "label": c.replace("_", " ").capitalize(),
                   "annotated": (c in d["gold"]) if d["gold"] is not None else None, "methods": {}}
            for m in methods:
                s = self.score(d, m, query, regex, c)
                if s is None:
                    row["methods"][m] = None
                    continue
                best = int(np.argmax(s))
                t = th.get((c, m, phrasing if m != "regex" else "-"))
                val = float(s[best]) - (1.0 if m == "llm" and s[best] >= 1 else 0.0)
                row["methods"][m] = {"score": round(val, 3), "pidx": best,
                                     "found": None if t is None else bool(s[best] >= t)}
            rows.append(row)
        return {"phrasing": phrasing, "calibrated": bool(th), "rows": rows}

    # ------------------------------------------------------------ results
    def results(self):
        def read(name):
            p = RESULTS / name
            return pd.read_csv(p).replace({np.nan: None}).to_dict("records") if p.exists() else []
        return {"retrieval_macro": read("retrieval_overall_macro.csv"),
                "retrieval_by_category": read("retrieval_by_category.csv"),
                "detection": read("detection.csv"),
                "llm_retrieval": read("llm_retrieval.csv"),
                "llm_detection": read("llm_detection.csv"),
                "alignment": [dict(r, category=r.get("category")) for r in
                              (pd.read_csv(PROCESSED / "alignment_report.csv").to_dict("records")
                               if (PROCESSED / "alignment_report.csv").exists() else [])]}
