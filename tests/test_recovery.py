import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from streamlit.testing.v1 import AppTest

from documind.answers import stream_claims
from documind.chat import respond
from documind.documents import Chunk
from documind.retrieval import route

quote = "The library opens at noon."
hits = [(Chunk("library", 1, quote), 1)]


def failure(code):
    r = requests.Response()
    r.status_code = code
    return requests.HTTPError(response=r)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.budget = Mock()
        self.budget.reserve.return_value = ""
        self.args = (
            "When does the library open?",
            hits,
            "Gemini",
            "dummy",
            self.budget,
            "English",
        )

    @patch("documind.chat.time.sleep")
    @patch("documind.chat.generate")
    def test_busy(self, generate, sleep):
        generate.side_effect = [failure(503), failure(503), {"answer": "noon"}]
        self.assertEqual(respond(*self.args)[0], "Gemini")
        self.assertEqual(self.budget.reserve.call_count, 3)
        self.assertLess(
            sleep.call_args_list[0].args[0], sleep.call_args_list[1].args[0]
        )
        generate.side_effect = [failure(503)] * 3
        mode, answer, error = respond(*self.args, semantic=True)
        self.assertEqual(mode, "Source text")
        self.assertIn("busy", error)
        self.assertIn("noon", answer["answer"])

    @patch("documind.chat.time.sleep")
    @patch("documind.chat.generate")
    def test_stop(self, generate, sleep):
        generate.side_effect = failure(429)
        self.assertIn("quota", respond(*self.args)[2])
        sleep.assert_not_called()
        generate.side_effect = failure(503)
        self.budget.reserve.side_effect = ["", "Session limit reached"]
        self.assertIn("limit", respond(*self.args)[2])
        self.assertEqual(generate.call_count, 2)

    def test_stream(self):
        preview = Mock()
        r = Mock()
        for evidence in ("A totally fabricated quote.", quote):
            raw = json.dumps(
                {
                    "claims": [
                        {
                            "answer": "At noon.",
                            "citations": [{"source": 1, "quote": evidence}],
                        }
                    ]
                }
            )
            r.iter_lines.return_value = [
                b"data: "
                + json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": s}]}}]}
                ).encode()
                for s in (raw[:13], raw[13:-2], raw[-2:])
            ]
            result = stream_claims(r, hits, preview, float("inf"))
            if evidence == quote:
                preview.assert_called_once_with(result["answer"])
            else:
                self.assertIsNone(result)
                preview.assert_not_called()

    def test_supported_calculation(self):
        from documind.answers import checked_claims

        items = [
            (Chunk("A", 1, "Cost is 4 credits."), 1),
            (Chunk("B", 2, "Cost is 6 credits."), 1),
        ]
        refs = [{"source": i, "quote": c.text} for i, (c, _) in enumerate(items, 1)]
        claim = {"answer": "2 * 4 + 2 * 6 = 20 credits", "citations": refs}
        self.assertEqual(
            len(checked_claims(json.dumps({"claims": [claim]}), items)["citations"]), 2
        )
        claim["answer"] = "Total is 20 credits."
        self.assertIsNone(checked_claims(json.dumps({"claims": [claim]}), items))

    def test_routes(self):
        self.assertEqual(route("When is lunch?", [], []), "Fast")
        for q in (
            "How much for 2 tickets?",
            "Compare both policies",
            "When and where?",
        ):
            self.assertEqual(route(q, [], []), "Deep")
        self.assertEqual(route("When is lunch?", [], [{}]), "Deep")

    @patch("documind.chat.gemini_key", return_value="dummy")
    @patch("documind.chat.respond")
    def test_retry_and_repeat(self, answer, key):
        answer.side_effect = [
            ("Source text", {"answer": "excerpt"}, "Gemini is busy."),
            ("Gemini", {"answer": "noon"}, ""),
        ]
        a = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60)
        a.secrets["GEMINI_API_KEY"] = "dummy"
        a.session_state["keyword_only"] = True
        a.run()

        def click(label):
            next(b for b in a.button if b.label == label).click().run()
            self.assertFalse(a.exception)

        click("Explore sample PDFs instead")
        q = "When is the library open?"
        a.text_input(key="question").input(q)
        click("Find answer")
        click("Retry answer")
        self.assertEqual(answer.call_args.args[0], q)
        self.assertEqual(answer.call_args.args[6], [])
        self.assertEqual(len(a.session_state["log"]), 1)
        a.text_input(key="question").input(q)
        click("Find answer")
        self.assertEqual(answer.call_count, 2)
        click("Clear files and chat")
        self.assertNotIn("last_request", a.session_state)
