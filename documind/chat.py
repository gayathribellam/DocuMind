"""Quota-aware generation with bounded failover."""

import os
import random
import sqlite3
import time

import requests

from .answers import FALLBACK, generate
from .retrieval import extract_answer
from .retrieval import hierarchy as sample_passages
from .retrieval import retrieve as retrieve


def respond(
    question,
    hits,
    provider,
    key,
    budget,
    language,
    history=(),
    summary=False,
    semantic=False,
    preview=None,
    progress=None,
):
    reason = ""
    if hits and provider != "Search only":
        primary = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
        backup = os.getenv("GEMINI_BACKUP") or "gemini-flash-latest"
        choices = [primary, backup, primary] if provider == "Gemini" else [None]
        deadline = time.monotonic() + (45 if summary else 25)
        retry_after = 0
        transient = False
        for attempt, model in enumerate(choices):
            if attempt == 2 and not transient:
                break
            transient = False
            try:
                if attempt:
                    if preview:
                        preview("")
                    delay = max(
                        retry_after, 0.6 * 2 ** (attempt - 1) + random.uniform(0, 0.25)
                    )
                    if time.monotonic() + delay + 3 >= deadline:
                        break
                    if progress:
                        progress(
                            f"Trying {model} in {delay:.1f}s (attempt {attempt + 1} of 3)…"
                        )
                    time.sleep(delay)
                reason = budget.reserve() if provider == "Gemini" else ""
                if reason:
                    break
                result = generate(
                    question,
                    hits,
                    key,
                    language,
                    provider,
                    history,
                    model=model,
                    preview=preview if provider == "Gemini" else None,
                    deadline=deadline,
                    read_timeout=max(
                        1, min(24 if summary else 12, deadline - time.monotonic())
                    ),
                )
                if result:
                    if model:
                        result["model"] = model
                    return provider, result, ""
                reason = "The generated citations could not be verified."
            except requests.HTTPError as error:
                code = error.response.status_code if error.response is not None else 0
                if code == 429:
                    reason = "Gemini quota reached. Try again later."
                    break
                if code not in (404, 408, 500, 502, 503, 504):
                    reason = "The answer service could not process this request."
                    break
                transient = code != 404
                reason = (
                    "Gemini is temporarily busy. Please try again shortly."
                    if code == 503
                    else "The answer service is temporarily unavailable."
                )
                header = error.response.headers.get("Retry-After", "").strip()
                if header and not header.isdecimal():
                    break
                retry_after = float(header or 0)
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ):
                transient = True
                retry_after = 0
                reason = "The provider did not respond in time."
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError,
                AttributeError,
                TypeError,
                sqlite3.Error,
            ):
                reason = "AI answers are temporarily unavailable."
                break
    fallback = None if summary else extract_answer(question, hits, history, semantic)
    return "Source text", fallback or {"answer": FALLBACK}, reason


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
