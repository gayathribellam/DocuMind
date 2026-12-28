import logging
import time
from collections import deque

from .answers import FALLBACK, excerpt, focus, generate, summary
from .documents import extract, split
from .search import Index
from .retrieval import children


class Limit:
    def __init__(self, n=12):
        self.events = deque()
        self.n = n

    def allow(self):
        now = time.monotonic()
        while self.events and now - self.events[0] >= 60:
            self.events.popleft()
        if len(self.events) >= self.n:
            return False
        self.events.append(now)
        return True


class Library:
    def __init__(
        self,
        files,
        models=None,
        mode="Recursive",
        ocr=False,
        language="eng",
        progress=None,
    ):
        self.files, self.pages, self.warnings = extract(files, ocr, language, progress)
        self.cache = {}
        self.models = models
        self.rebuild(mode)

    def rebuild(self, mode):
        if mode == "Semantic" and not self.models:
            raise ValueError("Semantic chunking requires neural search.")
        self.mode = mode
        chunks = split(self.pages, mode, self.models[0] if self.models else None)
        self.parents = {}
        self.sections = chunks
        self.index = Index(chunks, self.models, self.cache)
        self.notes = {
            name: summary([c for c in chunks if c.name == name]) for name in self.files
        }

    def enable_hybrid(self, models, progress=None):
        if self.models:
            return
        if progress:
            progress("Identifying sections and topic changes…")
        sections = split(self.pages, "Semantic", models[0])
        parents = children(sections)
        texts = list(dict.fromkeys(c.text for c in parents))
        for start in range(0, len(texts), 64):
            batch = texts[start : start + 64]
            if progress:
                progress(
                    f"Indexing passages {start + 1}–{start + len(batch)} of {len(texts)}"
                )
            self.cache.update(zip(batch, models[0](batch)))
        self.index = Index(list(parents), models, self.cache)
        self.sections = sections
        self.parents = parents
        self.mode = "Semantic"
        self.models = models

    def ask(
        self,
        q,
        method,
        k=3,
        scope=None,
        previous="",
        key="",
        language="English",
        provider="Excerpt",
    ):
        start = time.perf_counter()
        query = focus(q.strip(), previous)
        hits = self.index.search(query, method, k, scope)
        result = None
        if hits and provider != "Excerpt":
            result = generate(query, hits, key, language, provider)
        elif hits:
            result = excerpt(
                query, hits, self.models[1] if method == "Reranked" else None
            )
        ms = round((time.perf_counter() - start) * 1000)
        logging.getLogger("documind").info(
            "mode=%s hits=%d duration_ms=%d supported=%s",
            method,
            len(hits),
            ms,
            bool(result),
        )
        return {
            "question": q,
            "query": query,
            "method": method,
            "mode": provider,
            "ms": ms,
            "answer": result or {"answer": FALLBACK},
            "hits": [{**vars(p), "score": score} for p, score in hits],
        }
