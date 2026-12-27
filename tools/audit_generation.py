"""Small local generation audit. Run with python -m tools.audit_generation."""

import csv
from documind.service import Library
from documind.documents import samples
from documind.models import load_models


def audit():
    lib = Library(samples(), load_models())
    with open("examples/questions.csv", encoding="utf8") as f:
        cases = list(csv.DictReader(f))
    with open("reports/generation.csv", "w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["question", "reference", "response", "quote", "source", "page", "ms"]
        )
        for i in [2, 15, 22, 34, 45]:
            row = cases[i]
            reply = lib.ask(row["question"], "Reranked", provider="Ollama")
            a = reply["answer"]
            writer.writerow(
                [
                    row["question"],
                    row["answer"],
                    a["answer"],
                    a.get("quote"),
                    a.get("source"),
                    a.get("page"),
                    reply["ms"],
                ]
            )
            f.flush()


if __name__ == "__main__":
    audit()
