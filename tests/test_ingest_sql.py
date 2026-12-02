import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ingest import DATABASE_PATH, build_index


def make_dataset(root):
    root.mkdir()
    for folder in ("database", "documents", "emails", "logs", "slack"):
        (root / folder).mkdir()
    with sqlite3.connect(root / DATABASE_PATH) as db:
        db.executescript("""
            CREATE TABLE creators (creator_id TEXT PRIMARY KEY, name TEXT);
            CREATE TABLE payouts (
                payout_id TEXT PRIMARY KEY,
                creator_id TEXT REFERENCES creators(creator_id),
                amount_inr INTEGER, paid_at TEXT, status TEXT
            );
            INSERT INTO creators VALUES ('CR-012', 'Fixture Studio'), ('CR-014', 'Other Studio');
            INSERT INTO payouts VALUES ('PAY-014', 'CR-012', 80000, '2026-09-26T09:00:00Z', 'paid');
            INSERT INTO payouts VALUES ('PAY-015', 'CR-014', 90000, '2026-10-01T00:00:00Z', 'paid');
        """)
    (root / "documents/Creator_Checklist.md").write_text(
        "# Mandatory onboarding\nKYC verification is required before a payout.\n", encoding="utf-8"
    )
    (root / "emails/emails.json").write_text(json.dumps({"emails": [
        {"email_id": "EM-0100", "subject": "Q3 settlement PAY-014", "body": "KYC was pending."},
        {"email_id": "EM-0101", "subject": "PAY-014 override", "body": "Fixture Approver authorized PAY-014."},
    ]}), encoding="utf-8")
    (root / "slack/messages.json").write_text(json.dumps([
        {"message_id": "SL-0001", "channel": "security", "thread_id": "TH-011", "text": "PII and SDK exposure in fixture-build-bucket."},
        {"message_id": "SL-0002", "channel": "release", "thread_id": "TH-012", "text": "Unrelated draft."},
        {"message_id": "SL-0003", "channel": "security", "thread_id": "TH-011", "text": "The files were fixture-customers.csv and fixture-sdk.zip."},
    ]), encoding="utf-8")
    (root / "logs/cloud_acl_audit.json").write_text(json.dumps([
        {"bucket": "fixture-build-bucket", "status": "public", "timestamp": "2026-09-25T09:00:00Z"}
    ], indent=2), encoding="utf-8")
    (root / "logs/payment_gateway.csv").write_text(
        'id,event\n\nPAY-014,"settlement\npaid"\n', encoding="utf-8"
    )
    (root / "documents/Cloud_Standard.md").write_text(
        "# Storage permissions\nThe cloud configuration standard requires private ACLs for PII and SDK files.\n",
        encoding="utf-8",
    )


class IngestionTests(unittest.TestCase):
    def test_index_retains_record_context_and_locations(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset, index = base / "dataset", base / "index.sqlite3"
            make_dataset(dataset)
            self.assertEqual(set(build_index(dataset, index)), {"DOC", "EMAIL", "SQL", "SLACK", "LOG"})
            with sqlite3.connect(index) as db:
                records = {
                    citation: (parent, position, timestamp, status)
                    for citation, parent, position, timestamp, status in db.execute(
                        "SELECT citation, parent, position, timestamp, status FROM evidence"
                    )
                }
            self.assertIn("[DOC: Creator_Checklist.md#Mandatory onboarding]", records)
            self.assertIn("[LOG: payment_gateway.csv:3]", records)
            self.assertEqual(records["[SLACK: SL-0003]"][:2], ("security/TH-011", 3))
            self.assertEqual(records["[LOG: cloud_acl_audit.json:2]"][2:], ("2026-09-25T09:00:00Z", "public"))
            self.assertEqual(records["[SQL: payouts:PAY-014]"][2:], ("2026-09-26T09:00:00Z", "paid"))
            (dataset / "emails/emails.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "EMAIL"):
                build_index(dataset, index)
            with sqlite3.connect(index) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM evidence WHERE source = 'EMAIL'").fetchone()[0], 2)
