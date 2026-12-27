"""Stateless API: send files with each request; no server-side library identifiers."""

from functools import lru_cache
from threading import Lock
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from documind.models import load_models
from documind.service import Library, Limit
from documind.search import METHODS

app = FastAPI(title="DocuMind", version="1.0")
limit = Limit(30)
lock = Lock()
models = lru_cache(maxsize=1)(load_models)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def answer(
    files: list[UploadFile] = File(...),
    question: str = Form(..., min_length=1, max_length=480),
    method: str = Form("BM25"),
    ocr: bool = Form(False),
):
    if method not in METHODS or not question.strip():
        raise HTTPException(422, "Invalid search or question.")
    with lock:
        if not limit.allow():
            raise HTTPException(429, "Wait one minute.")
        if len(files) > 6 or sum(f.size or 0 for f in files) > 20 * 1024**2:
            raise HTTPException(413, "Upload too large.")
        if len({f.filename for f in files}) != len(files):
            raise HTTPException(422, "Use unique filenames.")
        try:
            library = Library(
                {f.filename: f.file.read() for f in files},
                models() if method in METHODS[2:] else None,
                ocr=ocr,
            )
            return library.ask(question, method)
        except ValueError as e:
            raise HTTPException(422, "Invalid or unreadable PDF collection.") from e
        except Exception as e:
            raise HTTPException(503, "Search unavailable.") from e
