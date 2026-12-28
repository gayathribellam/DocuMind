import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from documind.answers import cited_answer
from documind.budget import Budget
from documind.chat import respond, sample_passages
from documind.documents import Chunk, extract
from documind.service import Library


class UpgradeTests(unittest.TestCase):
    def test_shared_limit_is_atomic(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "usage.db"
            with ThreadPoolExecutor(max_workers=6) as pool:
                outcomes = list(
                    pool.map(lambda _: Budget(path, minute=3).reserve(), range(10))
                )
            self.assertEqual(outcomes.count(""), 3)
            self.assertIn("daily", Budget(path, daily=3).reserve())
            budget = Budget(path, per_session=1)
            self.assertEqual(budget.reserve(), "")
            self.assertIn("Session", budget.reserve())

    def test_large_pdf(self):
        with pymupdf.open() as doc:
            for i in range(1000):
                doc.new_page().insert_text(
                    (45, 50),
                    f"Record number {i + 1}."
                    if i < 999
                    else "The final signal is magenta.",
                )
            pdf = doc.tobytes()
        progress = []
        lib = Library({"records.pdf": pdf}, progress=progress.append)
        self.assertEqual(len(progress), 100)
        self.assertEqual(lib.ask("final signal", "BM25")["answer"]["page"], 1000)
        sample = sample_passages(lib.index.chunks, "records.pdf")
        self.assertEqual(
            (len(sample), sample[0][0].page, sample[-1][0].page), (24, 1, 1000)
        )

    def test_scan_batches(self):
        with pymupdf.open() as doc:
            for _ in range(21):
                doc.new_page()
            pdf = doc.tobytes()
        with (
            patch.object(pymupdf.Page, "get_textpage_ocr", return_value=object()),
            patch.object(
                pymupdf.Page,
                "get_text",
                side_effect=lambda **kw: "Scanned page" if "textpage" in kw else "",
            ),
        ):
            self.assertEqual(len(extract({"scan.pdf": pdf}, ocr=True)[1]), 21)

    def test_multi_page_and_fabricated_quotes(self):
        hits = [
            (Chunk("a.pdf", i, t), 1)
            for i, t in enumerate(["Apples are red.", "Pears are green."], 1)
        ]
        obj = {
            "answer": "Fruit colors vary.",
            "citations": [
                {"source": i, "quote": p.text} for i, (p, _) in enumerate(hits, 1)
            ],
        }
        result = cited_answer(json.dumps(obj), hits)
        self.assertEqual([r["page"] for r in result["citations"]], [1, 2])
        obj["citations"][1]["quote"] = "Pears are blue."
        self.assertIsNone(cited_answer(json.dumps(obj), hits))

    @patch("documind.answers.requests.post")
    def test_context_and_quota_fallback(self, post):
        hits = [(Chunk("a.pdf", 1, "The trains leave at noon."), 1)]
        response = {
            "answer": "At noon.",
            "citations": [{"source": 1, "quote": hits[0][0].text}],
        }
        post.return_value.json.return_value = {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps({"claims": [response]})}]}}
            ]
        }
        with TemporaryDirectory() as folder:
            budget = Budget(Path(folder) / "test.db", per_session=1)
            args = (
                "When do trains leave?",
                hits,
                "Gemini",
                "dummy-secret",
                budget,
                "English",
            )
            mode, result, _ = respond(*args, history=[{"question": "Rail timetable"}])
            self.assertEqual(mode, "Gemini")
            self.assertIn("[1]", result["answer"])
            self.assertIn("Rail timetable", str(post.call_args.kwargs["json"]))
            self.assertNotIn("dummy-secret", str(post.call_args.kwargs["json"]))
            self.assertIn("Session", respond(*args, summary=True)[2])
            self.assertIn("noon", respond(*args)[1]["answer"])
            post.assert_called_once()

    def test_gemini_secret_lookup(self):
        from documind.chat import gemini_key

        self.assertEqual(gemini_key({"gemini": {"api_key": " example "}}), "example")
        self.assertEqual(gemini_key({"GEMINI_API_KEY": "primary"}), "primary")
        self.assertEqual(gemini_key({"other": {"api_key": "unrelated"}}), "")

    def test_claim_guards(self):
        from documind.answers import checked_claims

        hits = [(Chunk("x", 1, "The fee is 12 dollars."), 1.0)]
        obj = {
            "claims": [
                {
                    "answer": "It costs 12 dollars.",
                    "citations": [{"source": 1, "quote": hits[0][0].text}],
                }
            ]
        }
        self.assertTrue(checked_claims(json.dumps(obj), hits))
        obj["claims"][0]["answer"] = "It costs 13 dollars."
        self.assertIsNone(checked_claims(json.dumps(obj), hits))
        self.assertTrue(checked_claims('{"claims":[]}', hits)["abstained"])

    @patch("documind.chat.generate")
    def test_timeout_backup(self, generate):
        import requests

        generate.side_effect = [requests.Timeout(), {"answer": "test"}]
        with TemporaryDirectory() as folder:
            budget = Budget(Path(folder) / "calls.db")
            mode, answer, _ = respond(
                "Why?",
                [(Chunk("x", 1, "An example."), 1)],
                "Gemini",
                "fake",
                budget,
                "English",
            )
            self.assertEqual(mode, "Gemini")
            self.assertEqual(len(budget.events), 2)
            self.assertNotEqual(
                generate.call_args_list[0].kwargs["model"], answer["model"]
            )

    def test_parent_and_references(self):
        from documind.retrieval import children, retrieve, queries
        from types import SimpleNamespace
        from unittest.mock import Mock

        parent = Chunk(
            "a",
            1,
            "See page 3 for the details on admission and fees. "
            + "Read the handbook for more information. " * 7,
        )
        target = Chunk("a", 3, "Admission costs three euros.")
        mapping = children([parent, target])
        child = next(c for c in mapping if c != parent and c.page == 1)
        index = Mock()
        index.search.return_value = [(child, 0.9)]
        lib = SimpleNamespace(
            models=True,
            parents=mapping,
            files=["a"],
            sections=[parent, target],
            index=index,
        )
        self.assertEqual(
            [x for x, _ in retrieve(lib, "admission", [], [])[2]], [parent, target]
        )
        self.assertEqual(len(queries("When is lunch and how long is dinner?", [])), 3)

    def test_table_structure(self):
        doc = Library({"Workshop.pdf": Path("benchmark/Workshop.pdf").read_bytes()})
        self.assertIn("Course: Clay; Fee: 38 credits; Seats: 17", doc.pages[0].text)
