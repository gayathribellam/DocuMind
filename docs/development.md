# How DocuMind works

[← Project overview](../README.md)

[Streamlit interface](../app.py) · [FastAPI endpoints](../api.py) · [Pipeline](../documind/service.py) · [Tests](../tests/)

Run commands from the repository root.

## Architecture

- **Documents** · PyMuPDF reads page text and renders previews. Install Tesseract English data for OCR on up to 15 image-only pages. Duplicate PDFs are skipped by content hash. Passages stay within their original PDF page.
- **Retrieval** · [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) encodes passages for FAISS. Hybrid scoring combines dense similarity (52%), normalized BM25 (28%) and TF-IDF (20%). [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) reranks up to eight candidates and scores candidate sentences. Use FAISS for multilingual search when English reranking is unsuitable.
- **Answers** · Excerpt mode returns original text. Gemini supports seven answer languages while preserving source quotes. Short follow-ups reuse the previous question. Each selected file is searched separately. Export the last ten turns with retrieved passages as JSON.
- **Validation** · Generated answers require an in-range source number and an exact quotation. Instructions inside documents are treated as untrusted. These checks cannot guarantee semantic correctness or prevent every prompt injection. Verify answers against the PDF.
- **Privacy** · Use non-sensitive documents on shared infrastructure. Keys pass through the server to Google. They are not included in exports or application logs. Use a restricted key, consider provider charges and clear the session afterwards. The public model files are cached on disk. Uploaded content and passage vectors stay in session memory. Preview highlights depend on searchable page text.
- **Limits** · Six files, 20 MB total, 160 pages and 1,200 passages. UI sessions allow five builds and twelve questions per minute. API requests are stateless and limited to 30 per minute per process. Add authentication, request limits at the proxy and isolated PDF workers before a production rollout.

## Run locally

Use Python 3.12 with an activated virtual environment. Install Tesseract language data for OCR. Set TESSDATA_PREFIX to the directory containing eng.traineddata if discovery fails.

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Set DOCUMIND_LOCAL=1 to enable Ollama and optionally set OLLAMA_MODEL. The default local model is qwen2.5-coder:7b. Never enable local model access on an untrusted public host. GEMINI_MODEL overrides the Gemini Flash alias. No shared API key is required. Streamlit Community Cloud runs app.py directly. The separate API uses the same Python modules.

```bash
python -m unittest discover -s tests -v
python evaluate.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open the API documentation at http://127.0.0.1:8000/docs or send a multipart request.

```bash
curl -F "files=@examples/Cedar Library.pdf" -F "question=What does color printing cost?" -F "method=BM25" http://127.0.0.1:8000/ask
```

## Docker

```bash
docker build -t documind .
docker run --rm -p 127.0.0.1:8501:8501 documind
docker run --rm -p 127.0.0.1:8000:8000 documind uvicorn api:app --host 0.0.0.0 --port 8000
```

The CI workflow runs tests on push and pull requests. Rebuild the fictional fixtures with python tools/fixtures.py. Model weights and user documents are excluded from the repository.
