import json
import unittest
from unittest.mock import patch

from db import compile_plan, execute, mask, propose, screen
from evaluate import CASES
from rag import Retriever, catalog, fuse

PLAN = dict(table="heart_data", operation="average", column="Cholesterol", group_by="Sex")


class Tests(unittest.TestCase):
    def test_fusion(self):
        self.assertEqual(fuse([(.6, ["a", "b"]), (.4, ["b", "c"])])[0][0], "b")

    def test_hybrid(self):
        def fake(texts):
            return [[1, 0] if "Cholesterol" in t else [0, 1] for t in texts]
        self.assertEqual(Retriever(catalog(), fake).search("Cholesterol")[0][0], "heart_data")

    def test_retrieval(self):
        index = Retriever(catalog(), None)
        for q, table, _ in CASES:
            self.assertIn(table, dict(index.search(q, "bm25")[:2]))

    def test_pii(self):
        with patch("db.generate") as model:
            for q in ["a@example.org", "+49 123 456789", "patient_id 42", "123-45-6789"]:
                with self.assertRaises(ValueError):
                    propose(q, None)
                self.assertEqual(mask(q), "[REDACTED]")
            model.assert_not_called()

    def test_invalid(self):
        for change in [dict(column="Age; DROP TABLE visits"), dict(table="mysql.user"),
                       dict(group_by="email"), dict(operation="delete"), dict(sql="SELECT 1")]:
            with self.assertRaises(ValueError):
                compile_plan(PLAN | change, catalog())

    def test_gate(self):
        with patch("db.connect") as conn:
            with self.assertRaises(PermissionError):
                execute(compile_plan(PLAN, catalog()), "Demo")
            conn.assert_not_called()

    def test_demo(self):
        for table in catalog():
            plan = compile_plan(dict(PLAN, table=table, operation="count", column="*", group_by=""), catalog())
            self.assertEqual(execute(plan, "Demo", approved=True), [{"metric": 250}])

    @patch.dict("os.environ", OPENROUTER_API_KEY="fake")
    def test_review(self):
        from streamlit.testing.v1 import AppTest
        with patch("db.generate", return_value=json.dumps(PLAN)), patch("db.connect", wraps=__import__("db").connect) as conn:
            app = AppTest.from_file("app.py").run()
            app.radio[1].set_value("bm25").run()
            app.chat_input[0].set_value(CASES[0][0]).run()
            next(b for b in app.button if b.label == "Reject").click().run()
            conn.assert_not_called()
            app.chat_input[0].set_value(CASES[0][0]).run()
            next(b for b in app.button if b.label.startswith("Approve")).click().run()
            app.run()
            self.assertEqual(conn.call_count, 1)
            self.assertEqual(len(app.dataframe), 1)

    @patch.dict("os.environ", OPENROUTER_API_KEY="fake")
    @patch("provider.urlopen")
    def test_provider(self, send):
        from io import BytesIO
        from provider import embed, generate
        send.side_effect = [
            BytesIO(b'{"data":[{"index":1,"embedding":[2]},{"index":0,"embedding":[1]}]}'),
            BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')]
        self.assertEqual(embed(["a", "b"]), [[1], [2]])
        self.assertEqual(generate("test"), "{}")
        for call, endpoint in zip(send.call_args_list, ["embeddings", "chat/completions"]):
            req = call.args[0]
            self.assertEqual(req.full_url, "https://openrouter.ai/api/v1/" + endpoint)
            self.assertEqual(req.get_header("Authorization"), "Bearer fake")

    @patch.dict("os.environ", OPENROUTER_API_KEY="")
    @patch("provider.urlopen")
    def test_missing_key(self, send):
        from provider import generate
        with self.assertRaises(RuntimeError):
            generate("test")
        send.assert_not_called()
