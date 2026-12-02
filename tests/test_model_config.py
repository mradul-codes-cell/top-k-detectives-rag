import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import rag
from answer import describe_service_error, format_answer, generate
from ingest import DATABASE_PATH, Evidence, build_index
from test_ingest_sql import make_dataset


GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_ENV = (
    f"RAG_BASE_URL={GROQ_URL}\n"
    'RAG_MODEL="openai/gpt-oss-120b" # answer model\n'
    "RAG_API_KEY=fixture-key\n"
)


class ModelConfigTests(unittest.TestCase):
    def test_approver_lookup_uses_authoritative_sql_rows_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, index = root / "dataset", root / "index.sqlite3"
            make_dataset(dataset)
            with closing(sqlite3.connect(dataset / DATABASE_PATH)) as db, db:
                db.executescript("""
                    CREATE TABLE employees (emp_id TEXT PRIMARY KEY, name TEXT);
                    ALTER TABLE payouts ADD COLUMN approved_by TEXT REFERENCES employees(emp_id);
                    INSERT INTO employees VALUES ('EMP-015', 'Fixture Approver');
                    UPDATE payouts SET approved_by = 'EMP-015' WHERE payout_id = 'PAY-014';
                """)
            build_index(dataset, index)
            argv = ["rag.py", "--index", str(index), "ask", "Who approved payout PAY-014?"]
            with patch.object(sys, "argv", argv), patch("rag.generate") as send, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(rag.main(), 0)
                send.assert_not_called()
            self.assertEqual(
                out.getvalue().strip(),
                "Fixture Approver (EMP-015) approved payout PAY-014. [SQL: payouts:PAY-014] [SQL: employees:EMP-015]",
            )

    def test_cited_record_can_supply_id_but_quote_must_still_support_an_amount(self):
        evidence = [
            Evidence("SQL", "[SQL: payouts:PAY-014]", "payouts", "payout_id: PAY-014 approved_by: EMP-015"),
            Evidence("SQL", "[SQL: employees:EMP-015]", "employees", "emp_id: EMP-015 name: Fixture Approver"),
        ]
        support = [{"id": 1, "quote": "approved_by: EMP-015"}, {"id": 2, "quote": "name: Fixture Approver"}]
        claims = [
            {"text": "Fixture Approver approved payout PAY-014.", "support": support},
            {"text": "Fixture Approver approved payout PAY-015.", "support": support},
            {"text": "The payout was INR 80000.", "support": support},
        ]
        output = format_answer({"claims": claims, "missing": []}, evidence)
        self.assertIn("Fixture Approver approved payout PAY-014.", output)
        self.assertIn("Withheld 2 claims", output)
        self.assertNotIn("PAY-015", output)
        self.assertNotIn("80000", output)

    def test_groq_retries_once_after_the_rate_limit_delay(self):
        headers = Message()
        headers["Retry-After"] = "7.53"
        limited = HTTPError(GROQ_URL, 429, "", headers, io.BytesIO(b"rate limited"))
        response = {"choices": [{"message": {"content": '{"claims":[],"missing":[]}'}}]}
        ok = io.BytesIO(json.dumps(response).encode())
        with (
            patch("answer.urlopen", side_effect=[limited, ok]) as send,
            patch("answer.time.sleep") as wait,
            redirect_stderr(io.StringIO()) as errors,
        ):
            result = generate("Test question?", [], "openai/gpt-oss-20b", GROQ_URL, api_key="fixture-key")
        self.assertEqual(result, {"claims": [], "missing": []})
        wait.assert_called_once_with(8)
        self.assertIn("Retrying once in 8s", errors.getvalue())
        self.assertEqual(send.call_count, 2)
        self.assertIs(send.call_args_list[0].args[0], send.call_args_list[1].args[0])
        payload = json.loads(send.call_args.args[0].data)
        self.assertEqual(payload["max_completion_tokens"], 1024)
        self.assertEqual(payload["reasoning_effort"], "low")

    def test_groq_does_not_retry_when_wait_exceeds_thirty_seconds(self):
        headers = Message()
        headers["Retry-After"] = "45"
        limited = HTTPError(GROQ_URL, 429, "", headers, io.BytesIO(b"rate limited"))
        with patch("answer.urlopen", side_effect=limited) as send, patch("answer.time.sleep") as wait:
            with self.assertRaises(HTTPError):
                generate("Test question?", [], "openai/gpt-oss-20b", GROQ_URL, api_key="fixture-key")
        send.assert_called_once()
        wait.assert_not_called()

    def test_groq_permission_error_reports_reason_and_redacts_credentials(self):
        body = {"error": {"message": "Model access denied for fixture-key and gsk_fixtureSecret."}}
        error = HTTPError(GROQ_URL, 403, "", {}, io.BytesIO(json.dumps(body).encode()))
        message = describe_service_error(error, "fixture-key")
        self.assertIn("Model access denied for [redacted] and [redacted].", message)
        self.assertIn("project and organization model permissions", message)

    def test_plain_network_edge_denial_is_distinct_from_model_permission_error(self):
        error = HTTPError(GROQ_URL, 403, "", {}, io.BytesIO(b"error code: 1010"))
        message = describe_service_error(error)
        self.assertIn("network edge denied the request (code 1010)", message)
        self.assertNotIn("model permissions", message)

    def test_exported_settings_win_and_file_key_stays_with_its_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / ".env"
            config.write_text(GROQ_ENV, encoding="utf-8")
            with patch.dict(os.environ, {"RAG_MODEL": "alternate-model"}, clear=True):
                self.assertEqual(rag.model_settings(config), {
                    "RAG_BASE_URL": GROQ_URL,
                    "RAG_MODEL": "alternate-model",
                    "RAG_API_KEY": "fixture-key",
                })
            with patch.dict(os.environ, {"RAG_BASE_URL": rag.DEFAULT_MODEL_URL}, clear=True):
                self.assertEqual(rag.model_settings(config)["RAG_API_KEY"], "")

    def test_invalid_config_error_does_not_include_the_value(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / ".env"
            config.write_text("RAG_API_KEY='fixture-key", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"^Invalid RAG_API_KEY setting in \.env on line 1\.$"):
                rag.model_settings(config)

    def test_ask_loads_groq_file_and_requires_a_key_only_for_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, index = root / "dataset", root / "index.sqlite3"
            make_dataset(dataset)
            build_index(dataset, index)
            config = root / ".env"
            config.write_text(GROQ_ENV, encoding="utf-8")
            argv = ["rag.py", "--index", str(index), "ask", "Who approved PAY-014?"]
            response = {"choices": [{"message": {"content": '{"claims":[],"missing":[]}'}}]}
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(sys, "argv", argv),
                patch.object(rag, "__file__", str(root / "rag.py")),
                patch("answer.urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as send,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertEqual(rag.main(), 0)
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, GROQ_URL + "/chat/completions")
                self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
                self.assertEqual(request.get_header("User-agent"), "RAG-Quest/1.0")
                self.assertEqual(json.loads(request.data)["model"], "openai/gpt-oss-120b")
                config.write_text(GROQ_ENV.replace("fixture-key", ""), encoding="utf-8")
                self.assertEqual(rag.main(), 1)
                self.assertIn("Set RAG_API_KEY", errors.getvalue())
                argv.append("--evidence")
                self.assertEqual(rag.main(), 0)
                self.assertEqual(send.call_count, 1)
