"""One bounded generation request per question or summary, with local fallback."""

import sqlite3

import requests

from .answers import FALLBACK, excerpt, focus, generate


def sample_passages(chunks, name, limit=24):
    selected = [c for c in chunks if c.name == name]
    if len(selected) > limit:
        selected = [
            selected[i * (len(selected) - 1) // (limit - 1)] for i in range(limit)
        ]
    return [(c, 1.0) for c in selected]


def respond(question, hits, provider, key, budget, language, history=(), summary=False):
    reason = ""
    if hits and provider != "Search only":
        try:
            reason = budget.reserve() if provider == "Gemini" else ""
            if not reason:
                result = generate(question, hits, key, language, provider, history)
                if result:
                    return provider, result, ""
                reason = "The generated citations could not be verified."
        except requests.HTTPError as error:
            code = error.response.status_code if error.response is not None else 0
            reason = (
                "Gemini quota reached. Try again later."
                if code == 429
                else f"Generation service returned HTTP {code}."
            )
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            sqlite3.Error,
        ):
            reason = "AI answers are temporarily unavailable."
    fallback = None if summary else excerpt(question, hits)
    return "Source text", fallback or {"answer": FALLBACK}, reason


def retrieve(lib, question, names, history):
    previous = " ".join(turn["question"] for turn in history[-2:])[-220:]
    query = focus(question, previous)
    method = "Reranked" if lib.models else "BM25"
    if names:
        hits = []
        for name in names:
            hits.extend(lib.index.search(query, method, 8 // len(names), name))
    else:
        hits = lib.index.search(query, method, 8)
    return query, method, hits


def gemini_key(secrets):
    """Read only Gemini-specific server configuration."""
    for section in (None, "gemini", "Gemini", "GEMINI"):
        settings = secrets if section is None else secrets.get(section, {})
        if not hasattr(settings, "get"):
            continue
        names = ("GEMINI_API_KEY", "gemini_api_key", "GEMINI_KEY")
        if section:
            names += ("api_key", "API_KEY")
        for name in names:
            value = settings.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""
