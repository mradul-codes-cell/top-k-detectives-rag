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
