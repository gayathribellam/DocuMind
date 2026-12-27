import csv, time
from pathlib import Path
from documind.documents import extract, split, samples
from documind.models import load_models
from documind.search import Index, METHODS
from documind.answers import excerpt


def run():
    _, pages, _ = extract(samples())
    idx = Index(split(pages), load_models())
    cases = list(csv.DictReader(open("examples/questions.csv", encoding="utf8")))
    rows = []
    for case in cases:
        q = case["question"]
        assert any(
            c.name == case["file"]
            and c.page == int(case["page"])
            and case["evidence"] in c.text
            for c in idx.chunks
        )
        for method in METHODS:
            start = time.perf_counter()
            hits = idx.search(q, method, 5)
            ms = 1000 * (time.perf_counter() - start)
            rank = next(
                (
                    i
                    for i, (c, _) in enumerate(hits, 1)
                    if c.name == case["file"] and c.page == int(case["page"])
                ),
                0,
            )
            a = (
                excerpt(q, hits[:3], idx.models[1] if method == "Reranked" else None)
                or {}
            )
            correct = a.get("source") == case["file"] and a.get("page") == int(
                case["page"]
            )
            supported = case["evidence"] in a.get("quote", "")
            rows.append(
                dict(
                    method=method,
                    question=q,
                    rank=rank,
                    hit1=int(rank == 1),
                    hit3=int(0 < rank <= 3),
                    mrr5=1 / rank if rank else 0,
                    precision3=int(0 < rank <= 3) / 3,
                    citation=int(correct),
                    answer=int(correct and supported),
                    ms=round(ms, 2),
                    first=hits[0][0].name + " p" + str(hits[0][0].page)
                    if hits
                    else "none",
                )
            )
    with open("reports/results.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
