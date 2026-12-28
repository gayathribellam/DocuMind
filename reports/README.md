# Can the search find the supporting sentence?

[← Project overview](../README.md)

The benchmark uses [50 authored questions](../examples/questions.csv) across five fictional handbooks and 25 pages. Each question has one labeled page and one supporting sentence. I used these fixtures during development, so results are descriptive and do not estimate performance on unseen documents.

| Search | Hit@1 | Hit@3 | MRR@5 | Correct citation | Evidence match | Mean search time |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 72% | 90% | .816 | 70% | 58% | 1.3 ms |
| BM25 | 76% | 84% | .828 | 72% | 60% | 1.0 ms |
| FAISS | **98%** | 100% | **.990** | 72% | 62% | 11.6 ms |
| Hybrid | 94% | 100% | .970 | 74% | 62% | 12.2 ms |
| Reranked | 96% | 100% | .980 | **96%** | **94%** | 109.9 ms |

FAISS ranked the correct page first in 49 of 50 cases. The reranked variant also uses a cross-encoder to pick sentences. It returned the expected evidence on the correct page in 47 cases. All three misses had the right page in the top three. Timings cover retrieval on the development machine, excluding indexing, sentence selection and generation. [Per-question results](results.csv)

A citation match checks file and page. An evidence match also requires the full reference sentence in the returned excerpt. These measures do not establish the faithfulness of generated answers. The benchmark contains answerable English questions only.

### Generation review

A separate [local generation run](generation.csv) used Qwen2.5 Coder 7B on five answerable questions, one per document. I compared each returned claim with its quoted sentence and the expected answer. Three answers addressed the question and were supported by the quoted source. Two were withheld by the generation and citation pipeline. This is 3/5 coverage and 3/3 supported among returned answers. It is too small to estimate general faithfulness or relevance. Gemini was tested with a simulated API response only.

Run `python -m tools.audit_generation` with Ollama to repeat the five cases. In the interface, a failed citation check can show a separately labeled related excerpt. These fallback excerpts do not count as generated answers.

[Inspect the evaluation notebook](../notebooks/08_rag_evaluation.ipynb) · [Trace the errors](../notebooks/09_error_analysis.ipynb)
