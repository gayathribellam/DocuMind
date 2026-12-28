import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

METHODS = ["TF-IDF", "BM25", "FAISS", "Hybrid", "Reranked"]


def words(s):
    return [w for w in re.findall(r"\w+", s.lower()) if w not in ENGLISH_STOP_WORDS]


class Index:
    def __init__(self, chunks, models=None, cache=None):
        self.chunks = chunks
        self.models = models
        texts = [c.text for c in chunks]
        self.tf = TfidfVectorizer(
            ngram_range=(1, 2) if len(texts) < 1200 else (1, 1),
            dtype=np.float32,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.sparse = self.tf.fit_transform(texts)
        self.bm = BM25Okapi([words(t) or ["_"] for t in texts])
        if models:
            cache = {} if cache is None else cache
            missing = list(dict.fromkeys(t for t in texts if t not in cache))
            if missing:
                cache.update(zip(missing, models[0](missing)))
            self.vec = np.stack([cache[t] for t in texts])
            self.index = faiss.IndexFlatIP(self.vec.shape[1])
            self.index.add(self.vec)

    def search(self, q, method="Reranked", k=4, scope=None):
        if not q.strip() or len(q) > 1500:
            raise ValueError("Use a short question.")
        if method not in METHODS:
            raise ValueError("Invalid retrieval method.")
        ids = [i for i, c in enumerate(self.chunks) if scope is None or c.name == scope]
        sparse = (self.sparse @ self.tf.transform([q]).T).toarray().ravel()
        bm = self.bm.get_scores(words(q))
        bm = np.maximum(bm, 0) / max(0.001, bm.max())
        scores = sparse if method == "TF-IDF" else bm if bm.max() > 0 else sparse
        if method in METHODS[2:]:
            if not self.models:
                raise ValueError("Neural search requires the model bundle.")
            values, indices = self.index.search(self.models[0]([q]), len(self.chunks))
            dense = np.zeros_like(sparse)
            dense[indices[0]] = values[0]
            scores = (
                dense if method == "FAISS" else 0.52 * dense + 0.28 * bm + 0.20 * sparse
            )
        ids = sorted(ids, key=lambda i: -scores[i])
        if method == "Reranked" and ids:
            ids = ids[: max(8, k)]
            logits = self.models[1]([(q, self.chunks[i].text) for i in ids]).ravel()
            scores[ids] = 0.35 * scores[ids] + 0.65 / (1 + np.exp(-logits))
            ids.sort(key=lambda i: -scores[i])
        return [(self.chunks[i], float(scores[i])) for i in ids[:k] if scores[i] > 0]
