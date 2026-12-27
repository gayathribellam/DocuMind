from collections import deque
import time, logging
from .documents import extract, split
from .answers import generate, excerpt, focus, summary, FALLBACK
from .search import Index, words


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
    def __init__(self, files, models=None, mode="Recursive", ocr=False, language="eng"):
        self.files, self.pages, self.warnings = extract(files, ocr, language)
        self.cache = {}
        self.models = models
        self.rebuild(mode)

    def rebuild(self, mode):
        if mode == "Semantic" and not self.models:
            raise ValueError("Semantic chunking requires neural search.")
        self.mode = mode
        chunks = split(self.pages, mode, self.models[0] if self.models else None)
        self.index = Index(chunks, self.models, self.cache)
        self.notes = {
            name: summary([c for c in chunks if c.name == name]) for name in self.files
        }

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
