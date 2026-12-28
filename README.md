# DocuMind

Ask a question across several PDFs, then open the page behind each answer. DocuMind finds relevant passages and shows the original wording for free. No API key is required for excerpts.

**[Open DocuMind](https://gayathribellam-documind.streamlit.app/)** · [Sample PDFs](examples/) · [Nine notebooks](notebooks/) · [Benchmark](reports/) · [Developer guide](docs/development.md)

## Try the sample library

1. Choose **Explore sample library**. Five fictional handbooks are included. The first neural search downloads two public ONNX models. Keyword search is available if downloading fails.
2. In **Chat**, select Cedar Library and Northbank Library. Ask “How much does color printing cost?” Compare the 30-cent and 20-cent policies on page 3 of their respective handbooks.
3. Open **Check source page** to inspect the highlights. Use **Retrieval Explorer** to see distractors and scores.
4. **Summary** offers extractive highlights and suggested questions. **Evaluation** shows the benchmark, independent of your files.

Use non-sensitive files on the public app. Optional Gemini answers require your own session key and consent. The key passes through the server to Google and provider charges may apply. Clear the session when finished.

## Is finding the right page enough?

FAISS ranked the expected page first for **49 of 50 questions**, yet its excerpts matched the full supporting sentence only 62% of the time. Reranking raised the evidence match rate to **94%** at a higher search cost.

![First page, correct citation and supporting sentence by search method](reports/figures/evidence.png)

These questions came from the five sample handbooks used during development. The scores measure retrieval on those documents. [See timings, missed sentences and the separate five-answer generation review](reports/).

## Follow a question through the code

| Step | Source | Experiment |
|---|---|---|
| Read a PDF and keep page numbers | [Documents](documind/documents.py) | [Chunking](notebooks/03_chunking_experiments.ipynb) |
| Rank passages for the question | [Search](documind/search.py) | [Retrieval comparison](notebooks/06_retrieval_comparison.ipynb) |
| Return an excerpt or check a generated quote | [Answers](documind/answers.py) | [Answer generation](notebooks/07_answer_generation.ipynb) |
| Check the result against a labeled sentence | [Evaluation script](evaluate.py) | [Error analysis](notebooks/09_error_analysis.ipynb) |

## Run locally

Use a Python 3.12 virtual environment in the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

[API, OCR and Docker instructions](docs/development.md) · [Tests](tests/) · [GitHub Actions](https://github.com/gayathribellam/DocuMind/actions)
