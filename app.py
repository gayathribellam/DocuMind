import json
import os
from itertools import count
from time import perf_counter

import pandas as pd
import streamlit as st

from documind.budget import Budget
from documind.chat import gemini_key, respond, retrieve, sample_passages
from documind.documents import preview, samples
from documind.models import load_models
from documind.retrieval import route
from documind.search import METHODS
from documind.service import Library, Limit

st.set_page_config(page_title="DocuMind · PDF research", layout="wide", page_icon="📚")
st.markdown(
    """<style>
.block-container{max-width:1180px;padding-top:2.7rem}
h1,h2,h3{letter-spacing:-.035em}
[data-testid=stSidebar]{background:#edf3f0}
[data-testid=stMetric]{background:#eef5f1;padding:14px;border-radius:12px}
[data-baseweb=tab-list]{gap:20px}
</style>""",
    unsafe_allow_html=True,
)
S = st.session_state
S.setdefault("epoch", 0)
S.setdefault("budget", Budget())
S.setdefault("summaries", {})
S.setdefault("limit", Limit())
S.setdefault("log", [])
S.setdefault("build_limit", Limit(5))
models = st.cache_resource(show_spinner=False)(load_models)


def reset():
    for k in list(S):
        if k not in ("epoch", "limit", "build_limit", "budget"):
            del S[k]
    S.epoch += 1


def forget_collection():
    for field in ("lib", "method", "question", "scope", "upload_error"):
        S.pop(field, None)
    S.log = []
    S.pop("last_request", None)
    S.pop("retry_answer", None)
    S.summaries = {}


def changed_files():
    forget_collection()
    S.pending_upload = True


def open_examples():
    forget_collection()
    S.epoch += 1
    S.pending_sample = True


def build(files):
    forget_collection()
    if not S.build_limit.allow():
        S.upload_error = "Five builds per minute. Wait a minute, then retry."
        return
    try:
        with st.status("Reading your PDFs…", expanded=False) as status:
            S.lib = Library(
                files, ocr=True, progress=lambda text: status.update(label=text)
            )
            if key and not S.get("keyword_only"):
                try:
                    status.update(label="Preparing semantic search…")
                    S.lib.enable_hybrid(
                        models(), lambda text: status.update(label=text)
                    )
                except Exception:
                    S.keyword_only = True
            status.update(label="Documents indexed", state="complete")
    except ValueError as e:
        S.upload_error = str(e)
    except Exception:
        S.upload_error = "Could not read this collection. Try one unlocked text PDF."


def provider_key():
    try:
        return gemini_key(st.secrets) or os.getenv("GEMINI_API_KEY", "").strip()
    except FileNotFoundError:
        return os.getenv("GEMINI_API_KEY", "").strip()


def evidence(answer):
    refs = answer.get("citations") or ([answer] if answer.get("source") else [])
    for index, ref in enumerate(refs, 1):
        st.text(f"[{index}] {ref['source']} · page {ref['page']}")
        st.text(ref["quote"])
        with st.expander("Check source page"):
            if st.button("Show page", key=f"show-{next(previews)}"):
                st.image(
                    preview(lib.files[ref["source"]], ref["page"], ref["quote"]),
                    width="stretch",
                )


previews = count()
key = provider_key()
st.caption("DOCUMIND    /    PDF RESEARCH")
st.title("Ask a question. Check the page.")
st.caption("Use non-sensitive files only. PDFs are processed on this server.")
uploads = st.file_uploader(
    "Upload PDFs to start asking questions",
    type="pdf",
    accept_multiple_files=True,
    key=f"upload{S.epoch}",
    on_change=changed_files,
)
st.caption("6 PDFs · 50 MB combined · up to 1,000 pages including 200 English scans")
with st.sidebar:
    st.title("DocuMind")
    st.button("Explore sample library", on_click=open_examples, width="stretch")
    st.button("Clear files and chat", on_click=reset, width="stretch")
    language = st.selectbox(
        "Answer language",
        ["English", "Hindi", "Telugu", "Spanish", "French", "German", "Japanese"],
    )
    follow = st.checkbox("Remember recent questions", value=True)
    st.caption(
        "Gemini limits · 12 requests per session per hour, 6 per minute and 100 per rolling day across this server. Questions and summaries share the allowance."
    )
    if os.getenv("DOCUMIND_LOCAL") == "1":
        local = st.checkbox("Use local Ollama")
    else:
        local = False

retry = "upload_error" in S and st.button("Retry indexing")
changed = S.pop("pending_upload", False)
sample = S.pop("pending_sample", False)
if sample:
    build(samples())
elif uploads and (changed or retry):
    if len({f.name for f in uploads}) != len(uploads):
        S.upload_error = (
            "Choose distinct filenames. Remove duplicates and upload again."
        )
    else:
        build({f.name: f.getvalue() for f in uploads})
elif retry and not uploads:
    build(S.lib.files if "lib" in S else samples())

if "upload_error" in S:
    st.error(S.upload_error)
if "lib" not in S:
    st.info(
        "Upload a readable PDF or open the samples to enable Find answer. You can draft your question now."
    )
    st.button("Explore sample PDFs instead", on_click=open_examples)
    st.text_input(
        "Question", placeholder="What are the key findings?", key="draft", max_chars=480
    )
    st.button("Find answer", type="primary", disabled=True)
    st.stop()

if "draft" in S:
    S.question = S.pop("draft")
lib = S.lib
names = list(lib.files)
st.success("Ready to ask questions · " + ", ".join(names))
if lib.warnings:
    with st.expander(f"Review {len(lib.warnings)} reading warnings"):
        for warning in lib.warnings:
            st.text(warning)
provider = "Search only"
if local:
    provider = "Ollama"
elif key:
    use_ai = st.toggle("Answer with Gemini", value=True)
    if use_ai:
        provider = "Gemini"
        st.caption(
            "Submitting sends your question, relevant text, filenames and recent chat context to Google. Summaries send selected passages. Turn off Gemini to search locally on this server."
        )
else:
    st.info(
        "Gemini is not configured. Search returns original PDF text with page references."
    )

scope = (
    st.multiselect(
        "Focus on up to three files, or leave empty for all",
        names,
        max_selections=3,
        key="scope",
    )
    if len(names) > 1
    else []
)
with st.form("ask", clear_on_submit=True):
    question = st.text_input(
        "Question",
        placeholder="What are the key findings?",
        key="question",
        max_chars=480,
    )
    submit = st.form_submit_button("Find answer", type="primary")
previous = S.get("last_request")
retrying = S.pop("retry_answer", False) and previous
if retrying:
    question = previous["question"]
    submit = True
if submit and not question.strip():
    st.warning("Enter a question about your PDF.")
if submit and question.strip():
    if not S.limit.allow():
        st.warning("You reached 12 searches in a minute. Wait a minute and try again.")
    else:
        history = (
            [
                {
                    "question": b[0]["question"],
                    "answer": b[0]["answer"]["answer"][:500],
                }
                for b in reversed(S.log[:6])
                if b[0]["scope"] == scope
            ]
            if follow
            else []
        )
        started = perf_counter()
        settings = (
            question.strip(),
            tuple(scope),
            provider,
            language,
            follow,
            bool(lib.models),
        )
        repeat = previous and previous["settings"] == settings and S.log
        if repeat:
            history = previous["history"]
        if repeat and not S.log[0][0]["reason"] and not retrying:
            st.caption(
                "Reused the last answer for this question and context. No model call."
            )
        else:
            live = st.empty()
            try:
                with st.status("Finding supporting pages…") as status:
                    if not lib.models and not S.get("keyword_only"):
                        try:
                            status.update(label="Preparing semantic search…")
                            lib.enable_hybrid(
                                models(), lambda text: status.update(label=text)
                            )
                        except Exception:
                            S.keyword_only = True
                    if repeat:
                        query, method, hits = previous["retrieval"]
                    else:
                        query, method, hits = retrieve(lib, question, scope, history)
                    elapsed = perf_counter() - started
                    status.update(label="Checking the evidence…")
                    mode, answer, reason = respond(
                        question,
                        hits,
                        provider,
                        key,
                        S.budget,
                        language,
                        history,
                        semantic=bool(lib.models),
                        preview=lambda text: live.text(text) if text else live.empty(),
                        progress=lambda message: status.update(label=message),
                    )
                    status.update(
                        label="Source passages ready" if reason else "Search complete"
                    )
                row = dict(
                    question=question,
                    query=query,
                    scope=scope,
                    mode=mode,
                    answer=answer,
                    method=method,
                    reason=reason,
                    timing=f"{route(question, scope, history) if lib.models else 'Keyword'} · Search {elapsed:.2f}s · Total {perf_counter() - started:.2f}s",
                    hits=[dict(**vars(c), score=score) for c, score in hits],
                )
                S.last_request = dict(
                    question=question,
                    settings=(*settings[:-1], bool(lib.models)),
                    history=history,
                    retrieval=(query, method, hits),
                )
                S.log = [[row]] + (S.log[1:] if repeat else S.log[:9])
            except Exception:
                st.error("Search failed. Try a shorter question or reload the PDF.")
                st.text(question)
            finally:
                live.empty()
if S.get("keyword_only"):
    st.caption("Semantic search is unavailable. Searching by keywords.")
    if st.button("Retry semantic search on the next question"):
        S.pop("keyword_only", None)


def retry_last():
    S.retry_answer = True


def display_answer(row, latest=False):
    with st.container(border=True):
        st.text(row["question"])
        if row["reason"]:
            st.warning(row["reason"] + " Showing local search results.")
            if (
                latest
                and provider == "Gemini"
                and S.get("last_request")
                and S.last_request["settings"][1:]
                == (tuple(scope), provider, language, follow, bool(lib.models))
            ):
                st.button("Retry answer", on_click=retry_last)
        if row.get("timing"):
            st.caption(row["timing"])
        st.caption(row["mode"] + " · " + row["answer"].get("model", row["method"]))
        if row["mode"] == "Source text" and row["answer"].get("source"):
            st.caption(
                "Related passages only. Check whether they answer your question."
            )
        else:
            st.text(row["answer"]["answer"])
        evidence(row["answer"])


if S.log:
    display_answer(S.log[0][0], latest=True)

chat, docs, notes, search, bench = st.tabs(
    ["Chat", "Documents", "Summary", "Retrieval Explorer", "Evaluation"],
    on_change="rerun",
    key="panels",
)
if chat.open:
    with chat:
        if len(S.log) < 2:
            st.caption(
                "Your latest answer appears above. Earlier questions and answers will appear here."
            )
        for batch in S.log[1:]:
            display_answer(batch[0])
        if S.log:
            st.download_button(
                "Export chat as JSON",
                json.dumps(S.log, ensure_ascii=False, indent=2),
                "documind-chat.json",
            )
if bench.open:
    with bench:
        st.subheader("How often did DocuMind answer correctly?")
        st.caption(
            "These fixed tests use fictional PDFs. Your uploads are never included in the scores."
        )
        audit = pd.read_csv("reports/live-review.csv")
        held = pd.read_csv("reports/holdout-compact.csv")
        left, right = st.columns(2)
        left.metric("Live questions passed", f"{audit.correct.sum()} / {len(audit)}")
        right.metric("Search-only checks passed", f"{held.correct.sum()} / {len(held)}")
        st.write(
            "The live review included a follow-up, a table and a missing fact. A fare calculation timed out. The separate search test requires all expected facts and the exact page set, or abstention for missing facts."
        )
        with st.expander("Inspect live answers"):
            st.dataframe(
                audit[["question", "expected", "observed", "mode", "correct"]],
                hide_index=True,
            )
        with st.expander("See where search missed"):
            st.dataframe(
                held.loc[held.correct == 0, ["question", "facts", "answer", "cited"]],
                hide_index=True,
            )
        st.subheader("How much time does adaptive search save?")
        st.image("reports/latency.png")
        st.caption(
            "Full reranks ten candidates. Auto can use eight for simple questions. Both passed 24 of 27 held-out checks. Timings exclude upload and Gemini."
        )
        st.subheader("Earlier retrieval experiments")
        st.caption(
            "Fixed benchmark · 50 authored questions · 25 pages · 5 fictional documents. These scores do not use your uploads."
        )
        results = pd.read_csv("reports/results.csv")
        summary = (
            results.groupby("method")[
                ["hit1", "hit3", "mrr5", "precision3", "citation", "answer", "ms"]
            ]
            .mean()
            .loc[METHODS]
        )
        st.bar_chart(
            summary[["hit1", "answer"]].rename(
                columns={
                    "hit1": "First page correct",
                    "answer": "Supporting sentence found",
                }
            ),
            stack=False,
            color=["#176e64", "#df8a4c"],
        )
        st.dataframe(summary.round(3), width="stretch")
        st.caption(
            "Hit@1 and Hit@3 measure page retrieval. MRR@5 rewards high ranks. Precision@3 has a maximum of 1/3 with one labeled page. Citation checks the returned page. Answer checks the exact reference sentence on that page. Latency is retrieval only in milliseconds."
        )
        st.write(
            "FAISS found the right first page most often. Reranking also scores individual sentences, which helped select the correct quote."
        )
        if st.checkbox("Show missed evidence"):
            st.dataframe(results[results.answer == 0], hide_index=True)
        st.download_button(
            "Download benchmark", results.to_csv(index=False), "benchmark.csv"
        )
        with st.expander("Local generation review · five sample questions"):
            st.caption(
                "Three answers matched their quoted evidence and two were withheld. This small local Ollama test does not evaluate Gemini. Latency includes generation."
            )
            st.dataframe(pd.read_csv("reports/generation.csv"), hide_index=True)
if docs.open:
    with docs:
        for col, label, val in zip(
            st.columns(3),
            ["Files", "Pages with text", "Passages"],
            [len(names), len(lib.pages), len(lib.index.chunks)],
        ):
            col.metric(label, val)
        name = st.selectbox("Preview", names)
        page = st.selectbox("Page", [p.page for p in lib.pages if p.name == name])
        if page and st.checkbox("Show PDF preview"):
            try:
                st.image(preview(lib.files[name], page), width=620)
            except Exception:
                st.warning(
                    "This page could not be previewed. You can still ask questions."
                )
        st.caption(
            "Remove a file from the uploader above to rebuild the collection and clear prior answers."
        )

if notes.open:
    with notes:
        name = st.selectbox("Summarize a document", names)
        passages = sample_passages(lib.sections, name)
        total = sum(c.name == name for c in lib.index.chunks)
        st.caption(
            f"Overview based on {len(passages)} of {total} passages, selected by section and page. Details can be missed."
        )
        if provider != "Search only":
            if st.button("Generate summary", type="primary"):
                with st.spinner("Summarizing the selected passages…"):
                    mode, result, reason = respond(
                        "Summarize the main ideas, supporting facts and conclusions.",
                        passages,
                        provider,
                        key,
                        S.budget,
                        language,
                        summary=True,
                    )
                    if reason:
                        st.warning(reason)
                    elif result.get("abstained"):
                        st.info(result["answer"])
                    elif result.get("source"):
                        S.summaries[(name, language, provider)] = result
            result = S.summaries.get((name, language, provider))
            if result:
                st.caption(result.get("model", provider))
                st.text(result["answer"])
                evidence(result)
        st.subheader("Highlights from the PDF")
        for page, text in lib.notes[name]:
            st.text(f"p. {page.page}   {text}")


if search.open:
    with search:
        st.subheader("How was the latest answer retrieved?")
        if not S.log:
            st.info("Ask a question above to see the ranked evidence.")
        else:
            for row in S.log[0]:
                st.text(row["query"])
                st.caption(row["method"] + " · " + str(len(row["hits"])) + " passages")
                st.caption(
                    "Ranking scores are not probabilities. Compare scores within a single search."
                )
                for i, hit in enumerate(row["hits"], 1):
                    with st.container(border=True):
                        st.text(
                            f"{i}   {hit['name']} · p. {hit['page']}   /   {hit['score']:.3f}"
                        )
                        st.text(hit["text"])
