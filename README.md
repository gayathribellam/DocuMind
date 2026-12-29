# DocuMind · Multi-document PDF question answering

**[Open DocuMind on Streamlit](https://gayathribellam-documind.streamlit.app/)** · [Notebooks](notebooks/) · [Test runs](https://github.com/gayathribellam/DocuMind/actions)

Upload PDFs, ask follow-up questions and compare answers against the original pages. Gemini can combine evidence from several pages. Switch off **Answer with Gemini** for search on the app server without sending questions to Google.

## What happens when Gemini is busy?

A 503 means the provider could not serve the request. DocuMind tries a backup model and can retry the primary after another transient failure. Each attempt counts toward the shared allowance. If generation still fails, DocuMind keeps your question and shows local evidence. Select **Retry answer** with the same settings to reuse those passages and the original conversation. If the app reports a quota limit, wait for the indicated reset.

Gemini answers appear one complete claim at a time after DocuMind checks the cited text. The full response is checked again before saving. An immediate repeat with identical settings and files reuses the last successful result in the session. Changing the collection clears that result. Open **Evaluation** to load the charts.

## How much faster is search?

| CPU benchmark | Median before | Median with Auto | Correct before and after |
|---|---:|---:|---:|
| [Development](reports/latency-challenge.csv) | 70.55 ms | 56.3 ms | 26/30 |
| [Held-out guides](reports/latency-holdout.csv) | 350 ms | 283.3 ms | 24/27 (88.9%) |

![Median and 95th percentile search time by dataset](reports/latency.png)

Median local search time fell **19.1% on the held-out set**. Each question ran three times with each policy, alternating order on a warm index. All 171 pairs matched on correctness, exact citation scoring, first-page hits and complete top-five coverage. These times cover retrieval and local excerpt selection. Upload, model startup, browser rendering and Gemini are excluded. The study reuses existing fictional test sets. It cannot establish unchanged accuracy for arbitrary uploads.

In one live Streamlit session with sample PDFs, Gemini answered the Cedar printing question in 2.72 s and the Northbank follow-up in 1.30 s on the server. Both cited page 3 and returned the correct prices of 30 and 20 cents. An immediate repeat took about 0.76 s from browser click to the reuse notice, with no new Gemini call. A combined calculation initially failed citation checks and the retry reached the shared limit. After tightening the calculation prompt, **Retry answer** reused the same evidence and returned the correct 500 cents in 0.79 s with both page references. That time excludes earlier failures and waiting for quota. These are individual [live observations](reports/response-review.csv).

Reproduce both comparisons with `python -m tools.score latency` from the project root. Explore [timings and individual errors](notebooks/10_response_time.ipynb).

## Earlier live evaluation

**7 of 8 live questions passed (87.5%).** I tested the Streamlit app in one session with the [three visitor guides](holdout/) and a [workshop table](benchmark/Workshop.pdf). The review used fictional documents and a small selected set of questions. It cannot predict accuracy on arbitrary PDFs.

| Live task | Result |
|---|---|
| Find a forgotten ferry bag and remember it in a follow-up | Pier 9 and 14 days, both citing page 3 |
| Combine facts from two pages | Both the lodge schedule and ladder policies were correct |
| Read a table | 17 seats for Clay, distinct from the 38-credit price |
| Identify missing information | Declined to invent an orchard postal code |
| Find the required refund ticket | Blue, with the 8-day deadline |
| Calculate one adult fare plus two bicycles | Timed out. Local fallback showed the prices but omitted the 13-token total |

[Review the eight results](reports/live-review.csv) · [Explore errors in the notebook](notebooks/09_error_analysis.ipynb)

The six substantive Gemini answers were relevant and supported by the cited pages on manual review. The correct refusal counts toward the seven successful outcomes. The timeout counts as a failure. The live questions overlap the offline fixtures and are scored separately. One additional six-page summary cited every page but changed “after a delay of 50 minutes” to “exceeding 50 minutes.” Check exact thresholds against the original wording.

## Can search find the right evidence without Gemini?

I froze [27 questions](holdout/questions.csv) on 18 pages after the first round of development. These use a separate set of three English PDFs. The [30 development cases](benchmark/questions.csv) include a table and deliberately similar documents. They informed changes and are excluded from the figures below.

| Search profile | All required pages in top 5 | Exact cited pages | Correct outcome |
|---|---:|---:|---:|
| [Previous version](reports/holdout-before.csv) | 24/24 | 14/24 | 14/27 (51.9%) |
| [Keywords](reports/holdout-keyword.csv) | 22/24 | 19/24 | 15/27 (55.6%) |
| [Compact hybrid](reports/holdout-compact.csv) | 24/24 | 23/24 | 24/27 (88.9%) |
| [BGE hybrid](reports/holdout-bge.csv) | 24/24 | 23/24 | 23/27 (85.2%) |

![Search outcomes by model on the 27-question test set](reports/held-out.png)

The compact profile improved answer selection by ten cases even though the baseline already retrieved all required pages. With Gemini disabled, the app returns source passages. A pass requires every labeled fact as text and exactly the expected page set. The three questions with no answer require abstention. The compact model withheld a valid ladder answer and returned related passages for two missing facts. A long passage can contain an expected phrase without explaining it. This test measures evidence selection, not the quality of generated prose.

[Compare models](notebooks/06_retrieval_comparison.ipynb) · [Scoring code](tools/score.py) · [Inspect the held-out results](notebooks/08_rag_evaluation.ipynb)

## Try the sample library

1. Choose **Explore sample library**. Five fictional handbooks are included. The first neural search downloads two public ONNX models. Keyword search is available if downloading fails.
2. Above the tabs, select Cedar Library and Northbank Library. Ask “How much does color printing cost?” Compare the 30-cent and 20-cent policies on page 3 of their respective handbooks.
3. Open **Check source page** to inspect the highlights. Use **Retrieval Explorer** to see distractors and scores.
4. In **Summary**, select a document and choose **Generate summary**. The app scores passages within each page, groups pages into contiguous sections and sends up to 24 representatives to Gemini. It keeps the first and last pages of long documents and displays coverage. This overview can omit details. The **Evaluation** tab shows a separate fixed benchmark.

## Earlier development experiments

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
| [10 · Response time](notebooks/10_response_time.ipynb) | Compare latency, coverage and failures by question |

## Architecture

- **Documents** · PyMuPDF reads pages in groups of ten. English OCR runs on up to 200 image-only pages with Tesseract. Duplicate PDFs are skipped by content hash. Read the warnings for skipped pages.
- **Retrieval** · [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) encodes passages for FAISS. Hybrid scoring combines dense similarity (52%), normalized BM25 (28%) and TF-IDF (20%). [MS MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) reranks up to ten candidates per subquery. The web app retrieves shorter sentences alongside their parent passages, then merges duplicate parents. English query rules expand short follow-ups and split compound questions. The app also follows up to two explicit page references within a document.
- **Answers** · PyMuPDF associates ruled table cells with headers where possible. With Gemini configured, DocuMind prepares semantic search during upload. This moves work to indexing and can increase upload time. Without a key, it prepares semantic search on the first question. DocuMind splits sections by topic and builds the index in batches of 64 passages. BM25 and TF-IDF remain available if the neural models fail to load. Gemini receives up to ten retrieved passages and up to six recent turns for the same file selection. Choose up to three files for a comparison. The app checks every returned quote against its source passage. A matching quote does not guarantee that the interpretation is correct.
- **Validation** · Each Gemini claim requires an in-range source number and a verbatim quote from the extracted text. Numeric checks flag some unsupported values. They do not verify calculations or entailment. Table quotes use normalized column labels. Instructions inside documents are treated as untrusted. These checks cannot guarantee semantic correctness or prevent every prompt injection. Verify answers against the PDF.
- **Privacy** · Use non-sensitive PDFs. When Gemini is enabled, submitting a question sends relevant text, filenames, your question and any enabled recent context to Google. Summaries send sampled passages. Clear the session when finished. The usage database records timestamps only.
- **Limits** · The web app accepts six files, 50 MB combined, up to 1,000 pages, 3 million extracted characters and 6,500 passages. Large scans may need splitting. The standalone search API retains a 20 MB limit and does not use the shared Gemini key.

## Gemini on Streamlit

Set `GEMINI_API_KEY` in the app’s Streamlit Secrets. For local use, put it in the ignored `.streamlit/secrets.toml`. Visitors never need to supply a key. Without a secret the app returns source text only. The default model is `gemini-3.1-flash-lite`. The backup is `gemini-flash-latest`. Set `GEMINI_MODEL` and `GEMINI_BACKUP` to override them.

The Fast route reranks eight candidates for short standalone factual questions. Deep uses ten for conversational and more complex queries. A timeout, eligible service error or invalid citation can trigger a backup attempt. Transient failures allow up to three calls overall with increasing randomized delays. HTTP 429 stops automatic retries. Read timeouts are up to 12 seconds for questions and 24 for summaries. The retry window is 25 or 45 seconds respectively, and a pending network read can run longer. Each attempt makes one Gemini call with a maximum of 2,048 output tokens. Attempts count even if the provider rejects them. The [usage limiter](documind/budget.py) allows 12 calls per browser session per rolling hour, 6 per minute and 100 per rolling 24 hours across one server. Clearing chat preserves the session counter. New sessions can reset the personal allowance. The shared SQLite counter can reset on container replacement and is separate on each replica. Set provider quotas too. App limits alone cannot guarantee a spending ceiling.

## Reproduce the search evaluation

After local setup, run these commands at the project root. They use local search only. No Gemini credentials are needed.

```bash
python -m tools.score keyword holdout
python -m tools.score compact holdout
python -m tools.score bge holdout
python -m tools.score compact
```

The last command evaluates the development set. For the previous implementation, run the current scoring script with the [original package at 3ec1881](https://github.com/gayathribellam/DocuMind/tree/3ec1881/documind) first on `PYTHONPATH` and pass `before holdout`. Use `python tools/score.py` for this historical comparison. The original 50-question study uses `python evaluate.py`. Notebook outputs include scores and examples, so browsing them requires no downloads.

The optional `DOCUMIND_PROFILE=bge` loads [BGE-M3](https://huggingface.co/Xenova/bge-m3) and [BGE reranker base](https://huggingface.co/Xenova/bge-reranker-base) locally. Their quantized weights total about 849 MB versus 142 MB for the compact pair, before runtime allocations. The web app keeps the compact default. Median search and answer-selection time on the evaluation machine was 425 ms for compact and 1,803 ms for BGE. Timing excludes indexing, generation and network calls. A one-case gap on a small set cannot establish general superiority.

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
