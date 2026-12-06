"""Three retrievers that score passages for a query. All return a float array aligned to the passage list."""
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(self, passages: list[str], k1: float = 1.5, b: float = 0.75):
        self.bm25 = BM25Okapi([tokenize(p) for p in passages], k1=k1, b=b)

    def score(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


class EmbeddingRetriever:
    """Pretrained sentence embeddings, cosine similarity. Passage vectors can be cached to disk."""
    name = "embedding"

    def __init__(self, passages: list[str], model_name: str, cache_path=None, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer
        import torch
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=device)
        if cache_path is not None and cache_path.exists():
            self.vecs = np.load(cache_path)
            assert len(self.vecs) == len(passages), "embedding cache is stale; delete it and rerun"
        else:
            self.vecs = self.model.encode(passages, batch_size=batch_size, normalize_embeddings=True,
                                          show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
            if cache_path is not None:
                np.save(cache_path, self.vecs)

    def score(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.vecs @ q


class RegexRetriever:
    """ToS;DR's docbot_regex for a case. Binary score; ignores the query wording."""
    name = "regex"

    def __init__(self, passages: list[str]):
        self.passages = passages

    def score_pattern(self, pattern: str) -> np.ndarray:
        rx = re.compile(pattern, re.IGNORECASE | re.DOTALL)
        return np.fromiter((1.0 if rx.search(p) else 0.0 for p in self.passages),
                           dtype=np.float32, count=len(self.passages))


def bm25_score_with_stats(bm25: BM25Okapi, query: str, passages: list[str]) -> np.ndarray:
    """Score passages that are NOT in the index, using the index's IDF and average length.

    Lets the prototype score a new policy with corpus-level statistics, so scores are on the
    same scale as the evaluation (and detection thresholds transfer).
    """
    q = tokenize(query)
    out = np.zeros(len(passages), dtype=np.float32)
    for i, p in enumerate(passages):
        toks = tokenize(p)
        dl = len(toks)
        if not dl:
            continue
        tf = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            f = tf.get(t, 0)
            if f:
                s += bm25.idf.get(t, 0.0) * f * (bm25.k1 + 1) / (f + bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl))
        out[i] = s
    return out
