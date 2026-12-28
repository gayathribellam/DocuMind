# DocuMind · Multi-document PDF question answering

**[Open DocuMind on Streamlit](https://gayathribellam-documind.streamlit.app/)** · [Notebooks](notebooks/) · [Test runs](https://github.com/gayathribellam/DocuMind/actions)

Upload PDFs, ask follow-up questions and compare answers against the original pages. Gemini can combine evidence from several pages. Switch off **Answer with Gemini** for search on the app server without sending questions to Google.

## Try the sample library

1. Choose **Explore sample library**. Five fictional handbooks are included. The first neural search downloads two public ONNX models. Keyword search is available if downloading fails.
2. In **Chat**, select Cedar Library and Northbank Library. Ask “How much does color printing cost?” Compare the 30-cent and 20-cent policies on page 3 of their respective handbooks.
3. Open **Check source page** to inspect the highlights. Use **Retrieval Explorer** to see distractors and scores.
4. In **Summary**, select a document and choose **Generate summary**. The app samples up to 24 passages across the file and displays coverage. The **Evaluation** tab shows a separate fixed benchmark.

## What the experiments showed

The benchmark uses [50 authored questions](examples/questions.csv) across five fictional handbooks and 25 pages. Each question has one labeled page and one supporting sentence. I used these fixtures during development, so results are descriptive and do not estimate performance on unseen documents.

| Search | Hit@1 | Hit@3 | MRR@5 | Correct citation | Evidence match | Mean search time |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 72% | 90% | .816 | 70% | 58% | 1.3 ms |
| BM25 | 76% | 84% | .828 | 72% | 60% | 1.0 ms |
| FAISS | **98%** | 100% | **.990** | 72% | 62% | 11.6 ms |
| Hybrid | 94% | 100% | .970 | 74% | 62% | 12.2 ms |
| Reranked | 96% | 100% | .980 | **96%** | **94%** | 109.9 ms |

FAISS ranked the correct page first in 49 of 50 cases. The reranked variant also uses a cross-encoder to pick sentences. It returned the expected evidence on the correct page in 47 cases. All three misses had the right page in the top three. Timings cover retrieval on the development machine, excluding indexing, sentence selection and generation. [Per-question results](reports/results.csv)

A citation match checks file and page. An evidence match also requires the full reference sentence in the returned excerpt. These measures do not establish the faithfulness of generated answers. The benchmark contains answerable English questions only.

### Generation review

A separate [local generation run](reports/generation.csv) used Qwen2.5 Coder 7B on five answerable questions, one per document. I compared each returned claim with its quoted sentence and the expected answer. Three answers addressed the question and were supported by the quoted source. Two were withheld by the generation and citation pipeline. This is 3/5 coverage and 3/3 supported among returned answers. It is too small to estimate general faithfulness or relevance. These numbers do not measure the Gemini workflow.

Run `python -m tools.audit_generation` with Ollama to repeat the five cases. In the interface, a failed citation check can show a separately labeled related excerpt. These fallback excerpts do not count as generated answers.

## Notebooks

| Stage | Investigation |
|---|---|
| [01 · Document extraction](notebooks/01_document_extraction.ipynb) | Recover pages, inspect text lengths and preview a source |
| [02 · Text preprocessing](notebooks/02_text_preprocessing.ipynb) | Duplicates, repeated headers and normalization |
| [03 · Chunking experiments](notebooks/03_chunking_experiments.ipynb) | Fixed, recursive and semantic splits |
| [04 · Embeddings](notebooks/04_embeddings.ipynb) | Multilingual paraphrase similarities |
| [05 · Vector database](notebooks/05_vector_database.ipynb) | Verify FAISS against direct cosine search |
| [06 · Retrieval comparison](notebooks/06_retrieval_comparison.ipynb) | Search quality and latency |
| [07 · Answer generation](notebooks/07_answer_generation.ipynb) | Compare sources and reject invalid quotations |
| [08 · RAG evaluation](notebooks/08_rag_evaluation.ipynb) | Retrieval, citation and evidence metrics |
| [09 · Error analysis](notebooks/09_error_analysis.ipynb) | Find where supporting evidence was missed |

## Architecture

- **Documents** · PyMuPDF reads pages in groups of ten. English OCR runs on up to 200 image-only pages with Tesseract. Duplicate PDFs are skipped by content hash. Read the warnings for skipped pages.
- **Retrieval** · [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) encodes passages for FAISS. Hybrid scoring combines dense similarity (52%), normalized BM25 (28%) and TF-IDF (20%). [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) reranks up to eight candidates and scores candidate sentences. Use FAISS for multilingual search when English reranking is unsuitable.
- **Answers** · On the first question DocuMind builds the hybrid index in batches of 64 passages. BM25 and TF-IDF remain available if the neural models fail to load. Gemini receives up to eight retrieved passages and up to three recent turns for the same file selection. Choose up to three files for a comparison. The app checks every returned quote against its source passage. A matching quote does not guarantee that the interpretation is correct.
- **Validation** · Generated answers require an in-range source number and an exact quotation. Instructions inside documents are treated as untrusted. These checks cannot guarantee semantic correctness or prevent every prompt injection. Verify answers against the PDF.
- **Privacy** · Use non-sensitive PDFs. When Gemini is enabled, submitting a question sends relevant text, filenames, your question and any enabled recent context to Google. Summaries send sampled passages. Clear the session when finished. The usage database records timestamps only.
- **Limits** · The web app accepts six files, 50 MB combined, up to 1,000 pages, 3 million extracted characters and 6,500 passages. Large scans may need splitting. The standalone search API retains a 20 MB limit and does not use the shared Gemini key.

## Gemini on Streamlit

Set `GEMINI_API_KEY` in the app’s Streamlit Secrets. For local use, put it in the ignored `.streamlit/secrets.toml`. Visitors never need to supply a key. Without a secret the app returns source text only. The default model is `gemini-flash-latest`. Set `GEMINI_MODEL` to override it.

Each question or summary can make one Gemini call with a maximum of 2,048 output tokens. Attempts count even if the provider rejects them. The [usage limiter](documind/budget.py) allows 12 calls per browser session per rolling hour, 6 per minute and 100 per rolling 24 hours across one server. Clearing chat preserves the session counter. New sessions can reset the personal allowance. The shared SQLite counter can reset on container replacement and is separate on each replica. Set provider quotas too. App limits alone cannot guarantee a spending ceiling.

## Run locally

Use Python 3.12 with an activated virtual environment. Install Tesseract language data for OCR. Set TESSDATA_PREFIX to the directory containing eng.traineddata if discovery fails.

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Set DOCUMIND_LOCAL=1 to enable Ollama and optionally set OLLAMA_MODEL. The default local model is qwen2.5-coder:7b. Never enable local model access on an untrusted public host. GEMINI_MODEL overrides the Gemini Flash alias. Streamlit Community Cloud runs app.py directly. The separate API uses the same Python modules.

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
