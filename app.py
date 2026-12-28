from pathlib import Path
from collections import Counter
import json, os
import pandas as pd
import streamlit as st
from documind.models import load_models
from documind.answers import excerpt
from documind.documents import Chunk
from documind.documents import samples, preview
from documind.service import Library, Limit
from documind.search import METHODS, words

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
S.setdefault("limit", Limit())
S.setdefault("log", [])
S.setdefault("build_limit", Limit(5))
models = st.cache_resource(show_spinner=False)(load_models)


def reset():
    for k in list(S):
        if k not in ("epoch", "limit", "build_limit"):
            del S[k]
    S.epoch += 1
    st.rerun()


def forget_collection():
    for field in ("lib", "method", "question", "scope", "upload_error"):
        S.pop(field, None)
    S.log = []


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
        with st.spinner("Reading pages and preparing the collection…"):
            pair = None
            if neural:
                try:
                    pair = models()
                except Exception:
                    st.warning("Model download unavailable. Using keyword search.")
            S.lib = Library(
                files, pair, chunk if pair or chunk != "Semantic" else "Recursive", ocr
            )
    except ValueError as e:
        S.upload_error = str(e)
    except Exception:
        S.upload_error = "Could not read this collection. Try one unlocked PDF with neural retrieval off."


st.caption("DOCUMIND    /    PDF RESEARCH")
st.title("Ask a question. Check the page.")
st.caption("Use non-sensitive PDFs only. Files are processed on this server. No API key needed for excerpts.")
uploads = st.file_uploader(
    "Upload PDFs to start asking questions",
    type="pdf", accept_multiple_files=True, key=f"upload{S.epoch}",
    on_change=changed_files,
)
st.caption("Up to 6 PDFs · 20 MB combined · 160 pages · Automatically indexed on upload")

with st.sidebar:
    st.title("DocuMind")
    with st.expander("Index settings"):
        neural = st.toggle(
            "Neural retrieval",
            value=False,
            help="Loads two shared CPU models. First use may take a minute.",
        )
        chunk = st.selectbox("Chunking", ["Recursive", "Fixed", "Semantic"])
        ocr = st.checkbox(
            "English OCR for scanned pages",
            value=True,
            help="Up to 15 image-only pages.",
        )
    rebuild = st.button("Apply index settings", disabled=not uploads and "lib" not in S, width="stretch")
    st.button("Explore sample library", on_click=open_examples, width="stretch")
    if st.button("Clear files, chat and key", width="stretch"):
        reset()
    st.divider()
    provider = st.radio(
        "Answer mode",
        ["Excerpt", "Gemini"]
        + (["Ollama"] if os.getenv("DOCUMIND_LOCAL") == "1" else []),
    )
    key = ""
    language = "English"
    consent = True
    if provider == "Gemini":
        st.caption(
            "Your key passes through this server to Google. Use a restricted key. Usage may incur charges. Clear the session when finished."
        )
        key = st.text_input("Your Gemini API key", type="password", key="visitor_key")
        consent = st.checkbox(
            "Send my question, relevant passages and follow-up context to Gemini."
        ) and bool(key)
    else:
        st.caption(
            "Excerpt mode quotes the best matching text in its original language."
        )
    if provider != "Excerpt":
        language = st.selectbox(
            "Answer language",
            ["English", "Hindi", "Telugu", "Spanish", "French", "German", "Japanese"],
        )

retry = "upload_error" in S and st.button("Retry indexing")
changed = S.pop("pending_upload", False)
sample = S.pop("pending_sample", False)
if sample:
    build(samples())
elif uploads and (changed or retry or rebuild):
    if len({f.name for f in uploads}) != len(uploads):
        S.upload_error = "Choose distinct filenames. Remove duplicates and upload again."
    else:
        build({f.name: f.getvalue() for f in uploads})
elif (retry or rebuild) and not uploads:
    build(S.lib.files if "lib" in S else samples())

if "upload_error" in S:
    st.error(S.upload_error)
    st.stop()
if "lib" not in S:
    st.button("Explore sample PDFs instead", on_click=open_examples)
    st.stop()

st.success("Ready to ask questions · " + ", ".join(S.lib.files))
with st.sidebar:
    if "lib" in S:
        lib = S.lib
        opts = list(reversed(METHODS)) if lib.models else ["BM25", "TF-IDF"]
        method = st.selectbox("Retriever", opts, key="method")
        k = st.slider("Retrieved passages", 1, 6, 3)
        if not lib.models:
            st.caption(
                "Keyword index active. Rebuild with neural retrieval to enable all methods."
            )

chat, docs, notes, search, bench = st.tabs(
    ["Chat", "Documents", "Summary", "Retrieval Explorer", "Evaluation"]
)
with bench:
    st.subheader("Which method finds the right evidence?")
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
lib = S.lib
names = list(lib.files)
with docs:
    for col, label, val in zip(
        st.columns(3),
        ["Files", "Pages with text", "Passages"],
        [len(names), len(lib.pages), len(lib.index.chunks)],
    ):
        col.metric(label, val)
    st.caption(
        f"{lib.mode} chunking · {len(lib.cache)} cached passage vectors · indexing replaces the current collection"
    )
    for warning in lib.warnings[:6]:
        st.text(warning)
    name = st.selectbox("Preview", names)
    page = st.selectbox("Page", [p.page for p in lib.pages if p.name == name])
    if page:
        st.image(preview(lib.files[name], page), width=620)
    if not uploads and st.button("Remove selected document"):
        remaining = {n: b for n, b in lib.files.items() if n != name}
        if not remaining:
            reset()
        S.lib = Library(remaining, lib.models, lib.mode, ocr)
        S.log = []
        S.epoch += 1
        st.rerun()
with notes:
    st.subheader("Key passages by document")
    st.caption(
        "Extractive summaries select representative sentences from different pages. Choose a suggested question and switch to Chat."
    )
    for name, items in lib.notes.items():
        with st.container(border=True):
            st.text(name)
            for p, s in items:
                st.text(f"p. {p.page}   {s}")
            for j, (p, s) in enumerate(items[:2]):
                terms = Counter(w for w in words(s) if len(w) > 3).most_common(3)
                if terms:
                    suggestion = (
                        f"What does {name} say about "
                        + ", ".join(w for w, _ in terms)
                        + "?"
                    )
                    if st.button(suggestion, key=f"suggest-{name}-{j}"):
                        S.question = suggestion
with chat:
    scope = st.multiselect(
        "Compare specific files or leave empty to search all", names, max_selections=3, key="scope"
    )
    follow = st.checkbox("Use the previous question for short follow-ups", value=True)
    if not consent:
        st.info("Enter a Gemini key and give consent in the sidebar, or select Excerpt for free answers.")
    with st.form("ask"):
        question = st.text_input(
            "Question",
            placeholder="Ask about a detail in your PDF…",
            key="question",
            max_chars=480,
        )
        submit = st.form_submit_button(
            "Find answer", type="primary", disabled=not consent
        )
    if submit and not question.strip():
        st.warning("Enter a question about your PDF.")
    if submit and question.strip():
        previous = S.log[0][0]["question"] if follow and S.log else ""
        if not S.limit.allow():
            st.warning("Please wait before asking another question.")
        else:
            try:
                with st.spinner("Checking the evidence…"):
                    batch = [
                        lib.ask(
                            question, method, k, n, previous, key, language, provider
                        )
                        for n in scope or [None]
                    ]
                    for row in batch:
                        if not row["answer"].get("source") and provider != "Excerpt":
                            hits = [
                                (Chunk(h["name"], h["page"], h["text"]), h["score"])
                                for h in row["hits"]
                            ]
                            alternative = excerpt(
                                row["query"],
                                hits,
                                lib.models[1] if method == "Reranked" else None,
                            )
                            if alternative:
                                row["answer"] = alternative
                                row["mode"] = (
                                    "Unverified generation · related excerpt only"
                                )
                    S.log = [batch] + S.log[:9]
            except Exception:
                st.error(
                    "Answer service unavailable. Check your key or model quota, or choose Excerpt."
                )
    if S.log:
        st.download_button(
            "Export chat as JSON",
            json.dumps(S.log, ensure_ascii=False, indent=2),
            "documind-chat.json",
        )
    for i, batch in enumerate(S.log):
        st.text(batch[0]["question"])
        for col, row in zip(st.columns(len(batch)), batch):
            with col.container(border=True):
                a = row["answer"]
                st.caption(f"{row['mode']} · {row['method']} · {row['ms']} ms")
                st.text(a["answer"])
                if a.get("source"):
                    st.text(f"{a['source']} · page {a['page']}")
                    if row["mode"] in ("Gemini", "Ollama"):
                        st.text(a["quote"])
                    if i == 0:
                        with st.expander("Check source page"):
                            st.image(
                                preview(lib.files[a["source"]], a["page"], a["quote"]),
                                width="stretch",
                            )
with search:
    st.subheader("How was the latest answer retrieved?")
    if not S.log:
        st.info("Ask a question in Chat to see the ranked evidence.")
    else:
        for row in S.log[0]:
            st.text(row["query"])
            st.caption(
                "Ranking scores are not probabilities. Compare scores within a single search."
            )
            for i, hit in enumerate(row["hits"], 1):
                with st.container(border=True):
                    st.text(
                        f"{i}   {hit['name']} · p. {hit['page']}   /   {hit['score']:.3f}"
                    )
                    st.text(hit["text"])
