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
            "candidates": [{"content": {"parts": [{"text": json.dumps(response)}]}}]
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
