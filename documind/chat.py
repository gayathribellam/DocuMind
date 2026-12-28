"""Quota-aware generation with at most one retry."""

import os
import time

import sqlite3

import requests

from .answers import FALLBACK, generate


from .retrieval import (
    extract_answer,
    hierarchy as sample_passages,
    retrieve as retrieve,
)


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
):
    reason = ""
    if hits and provider != "Search only":
        choices = [None]
        if provider == "Gemini":
            choices = [
                os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
                os.getenv("GEMINI_BACKUP", "gemini-flash-latest"),
            ]
        for attempt, model in enumerate(choices):
            try:
                if attempt:
                    time.sleep(0.75)
                reason = budget.reserve() if provider == "Gemini" else ""
                if reason:
                    break
                result = generate(
                    question, hits, key, language, provider, history, model=model
                )
                if result:
                    if model:
                        result["model"] = model
                    return provider, result, ""
                reason = "The generated citations could not be verified."
            except requests.HTTPError as error:
                code = error.response.status_code if error.response is not None else 0
                reason = (
                    "Gemini quota reached. Try again later."
                    if code == 429
                    else f"Generation service returned HTTP {code}."
                )
                if code not in (404, 408, 500, 502, 503, 504):
                    break
            except (requests.Timeout, requests.ConnectionError):
                reason = "The provider did not respond in time."
            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError,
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
