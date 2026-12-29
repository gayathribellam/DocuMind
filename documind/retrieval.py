"""Document structure, conversational queries and answer selection."""

import re
from collections import Counter, defaultdict
from .documents import Chunk, sentences
from .search import words


def queries(question, history):
    q = question.strip()
    if history and (
        len(words(q)) < 3
        or re.search(
            r"\b(it|they|those|there|their|this|them|that|what about|how about|and at)\b",
            q,
            re.I,
        )
    ):
        q = q + " Context: " + history[-1]["question"][:220]
    parts = re.split(
        r"\s+(?:and|also|then)\s+(?=what|which|who|when|where|how|why)",
        question,
        flags=re.I,
    )
    return list(dict.fromkeys([q] + (parts[:3] if len(parts) > 1 else [])))


def route(question, names, history):
    """Keep ambiguous, compound and conversational queries on the full path."""
    if history or len(names) > 1 or len(question.split()) > 14:
        return "Deep"
    simple = re.match(
        r"^(what|when|where|who|which|how (much|long|many|late|far))\b",
        question.strip(),
        re.I,
    )
    complex_terms = re.search(
        r"\b(and|or|also|then|compare|both|versus|each|total|difference|between|explain|summari\w*|why|calculate|combined|vs)\b|[0-9+*/=;]",
        question,
        re.I,
    )
    return "Fast" if simple and not complex_terms else "Deep"


def retrieve(lib, question, names, history, *, adaptive=True):
    qs = queries(question, history)
    method = "Reranked" if lib.models else "BM25"
    # Compare named PDFs independently to keep similar documents from crowding one another out.
    named = [n for n in lib.files if n.rsplit(".", 1)[0].lower() in question.lower()]
    scopes = names or (named[:3] if len(named) > 1 and not history else [None])
    fast = (
        adaptive
        and bool(lib.models)
        and len(scopes) == 1
        and route(question, names, history) == "Fast"
    )
    groups = []
    for name in scopes:
        for q in qs:
            ranked = lib.index.search(q, method, 8 if fast else 10, name)
            if ranked:
                groups.append(ranked)
    # Follow explicit page references in top results without crossing PDF boundaries.
    follow = []
    for group in groups:
        for c, _ in group[:2]:
            for page in re.findall(
                r"(?i)\b(?:see|refer to|on)\s+(?:page|p\.)\s*(\d+)\b", c.text
            ):
                target = (c.name, int(page))
                if target not in follow:
                    follow.append(target)
    for name, page in follow[:2]:
        linked = [
            (c, groups[0][0][1])
            for c in lib.sections
            if c.name == name and c.page == page
        ]
        if linked:
            groups.append(linked[:2])
    hits = {}
    for depth in range(10):
        for group in groups:
            if len(group) <= depth:
                continue
            child, score = group[depth]
            if depth >= 3 and score < group[0][1] * 0.48:
                continue
            parent = lib.parents.get(child, child)
            if parent not in hits and len(hits) < 10:
                hits[parent] = score
    return qs[0], method, list(hits.items())


def extract_answer(question, hits, history=(), semantic=False):
    """Use ranked parent passages, matching evidence across subquestions."""
    if not hits:
        return None
    q = queries(question, history)[0]
    if semantic:
        comparison = bool(
            re.search(
                r"\b(compare|versus|both|difference|each|and|vs)\b", question, re.I
            )
        ) and not question.lower().startswith("and ")
        refs = []
        for c, score in hits[: 4 if comparison else 1]:
            if score < 0.17 or (refs and score < hits[0][1] * 0.40):
                continue
            if any(x["source"] == c.name and x["page"] == c.page for x in refs):
                continue
            refs.append(dict(source=c.name, page=c.page, quote=c.text))
        if not refs:
            return None
        return {
            "answer": "\n".join(r["quote"] for r in refs),
            "citations": refs,
            **refs[0],
        }
    terms = set(words(q))
    candidates = []
    for rank, (chunk, score) in enumerate(hits):
        label = set(words(chunk.name))
        content = terms - label
        for sentence in sentences(chunk.text):
            overlap = content.intersection(words(sentence))
            if not overlap or len(sentence) < 8:
                continue
            value = score * (1 + len(overlap)) / (1 + rank * 0.15)
            candidates.append((value, rank, chunk, sentence, overlap))
    candidates.sort(key=lambda item: -item[0])
    if not candidates:
        return None
    refs = []
    covered = set()
    comparison = bool(
        re.search(
            r"\b(compare|versus|both|difference|different|each|and|vs)\b",
            question,
            re.I,
        )
    )
    for value, rank, c, s, overlap in candidates:
        if refs and (not comparison or len(refs) >= 4):
            break
        if refs and (value < candidates[0][0] * 0.22 or rank > 4):
            continue
        if refs and not overlap - covered and c.name in {x["source"] for x in refs}:
            continue
        if (
            refs
            and c.name not in {x["source"] for x in refs}
            and c.name.rsplit(".", 1)[0].lower() not in q.lower()
            and not re.search(r"compare|both|each|different", question, re.I)
        ):
            continue
        refs.append(dict(source=c.name, page=c.page, quote=s))
        covered.update(overlap)
    return {"answer": "\n".join(r["quote"] for r in refs), "citations": refs, **refs[0]}


def hierarchy(chunks, name, limit=24):
    """Rank sentences per passage, aggregate by page, then by contiguous sections."""
    pages = defaultdict(list)
    for c in chunks:
        if c.name == name:
            pages[c.page].append(c)
    scores = Counter()
    for group in pages.values():
        scores.update(set(words(" ".join(c.text for c in group))))

    def salience(text):
        terms = set(words(text))
        return sum(scores[w] for w in terms) / max(1, len(terms) ** 0.65)

    representatives = []
    for group in pages.values():
        best = max(group, key=lambda c: salience(c.text))
        representatives.append(best)
    if len(representatives) <= limit:
        return [(p, 1.0) for p in representatives]
    return [
        (
            representatives[0 if i == 0 else -1]
            if i in (0, limit - 1)
            else max(
                representatives[
                    i * len(pages) // limit : (i + 1) * len(pages) // limit
                ],
                key=lambda c: salience(c.text),
            ),
            1.0,
        )
        for i in range(limit)
    ]


def children(chunks):
    mapping = {}
    for c in chunks:
        mapping[c] = c
        if len(mapping) >= 12000:
            continue
        if len(c.text) < 240:
            continue
        for s in sentences(c.text):
            if 36 <= len(s) < len(c.text):
                mapping.setdefault(Chunk(c.name, c.page, s), c)
                if len(mapping) >= 12000:
                    break
    return mapping
