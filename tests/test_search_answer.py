import tempfile
import unittest
from pathlib import Path

from ingest import build_index
from search import retrieve
from test_ingest_sql import make_dataset


class SearchTests(unittest.TestCase):
    def test_cross_source_retrieval_and_thread_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, index = root / "dataset", root / "index.sqlite3"
            make_dataset(dataset)
            build_index(dataset, index)
            results = retrieve(index, "Which bucket exposed PII and SDK files under the cloud standard?", 14)
            citations = {row.citation for row in results}
            self.assertTrue({
                "[LOG: cloud_acl_audit.json:2]", "[SLACK: SL-0001]", "[SLACK: SL-0003]",
                "[DOC: Cloud_Standard.md#Storage permissions]",
            }.issubset(citations))
            self.assertNotIn("[SLACK: SL-0002]", citations)
            self.assertEqual(retrieve(index, "quuxneverfound", 14), [])

    def test_optional_vectors_rank_a_paraphrase_and_leave_keyword_mode_available(self):
        from array import array
        from unittest.mock import patch
        from search import build_embeddings, semantic_search

        def fake_embeddings(model, texts):
            return [
                array("f", [1, 0]) if "Mandatory" in text or text == "eligibility prereqs"
                else array("f", [0, 1])
                for text in texts
            ]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, index = root / "dataset", root / "index.sqlite3"
            make_dataset(dataset)
            build_index(dataset, index)
            with patch("search.embed_texts", side_effect=fake_embeddings):
                self.assertGreater(build_embeddings(index, "fixture"), 0)
                votes = semantic_search(index, "eligibility prereqs", limit=1)
            self.assertEqual(votes[0][1].citation, "[DOC: Creator_Checklist.md#Mandatory onboarding]")
            self.assertEqual(retrieve(index, "eligibility prereqs", 14)[0:1], [])
            self.assertEqual(retrieve(index, "eligibility prereqs", 14, votes)[0], votes[0][1])


class AnswerTests(unittest.TestCase):
    def test_request_and_partial_answer_with_invalid_numbers_and_quotes(self):
        import io
        import json
        from unittest.mock import patch

        from answer import format_answer, generate
        from ingest import Evidence

        evidence = [Evidence(
            "EMAIL", "[EMAIL: EM-0101]", "Payout confirmation",
            "Fixture Approver disbursed INR 80,000.00 for PAY-014.",
        )]
        answer = {
            "claims": [
                {"text": "The creator received INR 80000 for PAY-014.", "support": [
                    {"id": 1, "quote": "disbursed INR 80,000.00 for PAY-014."}
                ]},
                {"text": "The creator received INR 90000.", "support": [
                    {"id": 1, "quote": "disbursed INR 80,000.00"}
                ]},
                {"text": "The payout was reversed.", "support": [
                    {"id": 1, "quote": "the payout was reversed"}
                ]},
                {"text": "The creator was verified.", "support": [
                    {"id": 2, "quote": "verified"}
                ]},
            ],
            "missing": ["Creator's verification status"],
        }
        envelope = {"choices": [{"message": {"content": json.dumps(answer)}}]}
        with patch("answer.urlopen", return_value=io.BytesIO(json.dumps(envelope).encode())) as send:
            result = generate("How much was paid?", evidence, "test-model", "http://127.0.0.1:11434/v1")
            self.assertEqual(send.call_count, 1)
            request = send.call_args.args[0]
            payload = json.loads(json.loads(request.data)["messages"][1]["content"])
            self.assertEqual(payload["evidence"][0]["citation"], "[EMAIL: EM-0101]")
        output = format_answer(result, evidence)
        self.assertIn("INR 80000 for PAY-014. [EMAIL: EM-0101]", output)
        self.assertIn("Withheld 3 claims", output)
        self.assertIn("Unconfirmed", output)
        self.assertNotIn("INR 90000", output)
