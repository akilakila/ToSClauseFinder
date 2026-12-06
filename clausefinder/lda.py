"""Query likelihood with an LDA-smoothed document language model (Wei & Croft, SIGIR 2006).

    P(w|d) = lam * [ N_d/(N_d+mu) * P_ml(w|d) + mu/(N_d+mu) * P(w|C) ] + (1 - lam) * sum_z P(w|z) P(z|d)
    score(q, d) = sum_{w in q} log P(w|d)

With lam = 1 this is plain Dirichlet-smoothed query likelihood (`ql`), reported alongside so the
LDA term's contribution is visible. Topics are fit once on all corpus passages and cached.

    python -m clausefinder.lda fit --topics 100
"""
import argparse
import time
import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from .config import PROCESSED
from .retrievers import tokenize

MODEL_PATH = PROCESSED / "lda_model.joblib"
THETA_PATH = PROCESSED / "lda_theta.npy"


def _analyzer(text):
    return tokenize(text)


def fit(passages: list[str], n_topics: int = 100, seed: int = 0):
    t = time.time()
    vec = CountVectorizer(analyzer=_analyzer, min_df=5, max_df=0.5)
    X = vec.fit_transform(passages)
    print(f"vocabulary {X.shape[1]} terms, {X.nnz} nonzeros ({time.time()-t:.0f}s)")
    lda = LatentDirichletAllocation(n_components=n_topics, learning_method="online", batch_size=4096,
                                    max_iter=10, n_jobs=-1, random_state=seed, evaluate_every=-1)
    theta = lda.fit_transform(X)
    print(f"LDA fit: {n_topics} topics in {time.time()-t:.0f}s, perplexity {lda.perplexity(X[:5000]):.0f} (first 5k passages)")
    joblib.dump({"vectorizer": vec, "lda": lda, "collection_tf": np.asarray(X.sum(axis=0)).ravel()}, MODEL_PATH)
    np.save(THETA_PATH, theta.astype(np.float32))
    return vec, lda, theta


def top_words(n=10):
    m = joblib.load(MODEL_PATH)
    vocab = np.array(m["vectorizer"].get_feature_names_out())
    return [" ".join(vocab[np.argsort(-c)[:n]]) for c in m["lda"].components_]


class LDAModel:
    """Loaded once; builds a scorer for any passage list (corpus or a new policy)."""

    def __init__(self, path=MODEL_PATH):
        m = joblib.load(path)
        self.vec, self.lda = m["vectorizer"], m["lda"]
        ctf = m["collection_tf"].astype(np.float64)
        self.p_c = (ctf + 1) / (ctf.sum() + len(ctf))                    # P(w|C), add-one
        phi = self.lda.components_
        self.phi = phi / phi.sum(axis=1, keepdims=True)                   # K x V, P(w|z)
        self.vocab = self.vec.vocabulary_

    def index(self, passages, theta=None):
        return LDAIndex(self, passages, theta)


class LDAIndex:
    def __init__(self, model: LDAModel, passages, theta=None):
        self.m = model
        self.X = sparse.csc_matrix(model.vec.transform(passages), dtype=np.float32)
        self.N = np.asarray(self.X.sum(axis=1)).ravel()
        self.theta = theta if theta is not None else model.lda.transform(self.X).astype(np.float32)

    def score(self, query: str, lam: float = 0.7, mu: float = 50.0) -> np.ndarray:
        ids = [self.m.vocab[t] for t in tokenize(query) if t in self.m.vocab]
        if not ids:
            return np.zeros(len(self.N), dtype=np.float32)
        tf = self.X[:, ids].toarray()                                     # passages x |q|
        p = (tf + mu * self.m.p_c[ids][None, :]) / (self.N[:, None] + mu)  # Dirichlet-smoothed P(w|d)
        if lam < 1.0:
            p = lam * p + (1 - lam) * (self.theta @ self.m.phi[:, ids])    # mix in sum_z P(w|z)P(z|d)
        return np.log(p).sum(axis=1).astype(np.float32)


class LDARetriever:
    """Evaluation wrapper over the whole corpus. name 'lda' (lam=0.7) or 'ql' (lam=1, no topics)."""

    def __init__(self, passages, lam: float = 0.7, mu: float = 50.0):
        theta = np.load(THETA_PATH) if THETA_PATH.exists() else None
        if theta is not None and len(theta) != len(passages):
            theta = None
        self.idx = LDAModel().index(passages, theta)
        self.lam, self.mu = lam, mu

    def score(self, query: str) -> np.ndarray:
        return self.idx.score(query, self.lam, self.mu)


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--topics", type=int, default=100)
    sub.add_parser("topics")
    a = ap.parse_args()
    # import through the package so the pickled analyzer is clausefinder.lda._analyzer, not __main__._analyzer
    from clausefinder.lda import fit as _fit, top_words as _top_words
    if a.cmd == "fit":
        _fit(pd.read_parquet(PROCESSED / "passages.parquet").text.tolist(), a.topics)
        for i, w in enumerate(_top_words()):
            print(i, w)
    else:
        for i, w in enumerate(_top_words()):
            print(i, w)
