"""Score the public application's evidence and no-provider answers separately."""

import csv
import re
import sys
import time
from pathlib import Path

from documind.chat import retrieve, respond
from documind.service import Library
from documind.models import load_models
from documind.answers import FALLBACK


def run(profile, dataset="benchmark"):
    label = "holdout" if dataset == "holdout" else "challenge"
    files = {p.name: p.read_bytes() for p in sorted(Path(dataset).glob("*.pdf"))}
    lib = Library(files)
    if profile != "keyword":
        lib.enable_hybrid(
            load_models() if profile == "before" else load_models(profile)
        )
    with open(Path(dataset) / "questions.csv", encoding="utf8") as data:
        cases = list(csv.DictReader(data))
    results = []
    for case in cases:
        q = case["question"]
        expected = set(filter(None, case["pages"].split("|")))
        history = (
            [dict(question=case["previous"], answer="")] if case["previous"] else []
        )
        start = time.perf_counter()
        query, method, hits = retrieve(lib, q, [], history)
        mode, a, _ = respond(
            q,
            hits,
            "Search only",
            "",
            None,
            "English",
            history,
            **({} if profile == "before" else {"semantic": bool(lib.models)}),
        )
        ms = round((time.perf_counter() - start) * 1000, 1)
        pages = list(dict.fromkeys(f"{Path(c.name).stem}:{c.page}" for c, _ in hits))
        refs = a.get("citations") or ([a] if a.get("source") else [])
        cited = {f"{Path(c['source']).stem}:{c['page']}" for c in refs}
        abstain = a["answer"] == FALLBACK
        facts = all(
            re.search(r"(?<!\w)" + re.escape(fact) + r"(?!\w)", a["answer"], re.I)
            for fact in case["facts"].split("|")
        )
        results.append(
            dict(
                **case,
                profile=profile,
                query=query,
                ranked="|".join(pages),
                answer=a["answer"],
                cited="|".join(sorted(cited)),
                recall5=len(expected.intersection(pages[:5])) / len(expected)
                if expected
                else None,
                complete5=int(expected <= set(pages[:5])) if expected else None,
                first=int(pages and pages[0] in expected or False)
                if expected
                else None,
                citation=int(expected == cited) if expected else None,
                correct=int(
                    expected == cited and facts and not abstain if expected else abstain
                ),
                ms=ms,
            )
        )
    with open(
        f"reports/{label}-{profile}.csv", "w", encoding="utf8", newline=""
    ) as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(
        profile,
        {
            k: sum(r[k] or 0 for r in results)
            for k in ("first", "complete5", "citation", "correct")
        },
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
