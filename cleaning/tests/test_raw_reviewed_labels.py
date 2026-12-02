import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_identity import content_key
from raw_reviewed_labels import FIELDS, REFERENCE, load_reviewed_labels, reference_rows
from records import writer


class ReviewedDictionaryLabelTests(unittest.TestCase):
    def test_matches_both_reviewed_french_dictionary_members(self):
        rows = reference_rows(REFERENCE)
        keys = load_reviewed_labels()
        self.assertEqual(len(keys), 5)
        self.assertEqual(len({r["v2_work_id"] for r in rows}), 4)
        members = [r for r in rows if r["review_id"] == "larousse-french"]
        self.assertEqual(
            {r["source_id"].split("#")[-1] for r in members}, {"424", "493"}
        )
        for r in members:
            fingerprint = bytes.fromhex(r["raw_text_sha256"])
            self.assertIn((fingerprint, "433"), keys)
            self.assertNotIn((fingerprint, "443"), keys)
            self.assertNotIn(
                (content_key(r["title"], "another description"), "433"), keys
            )

    def test_rejects_incomplete_or_ambiguous_review_evidence(self):
        rows = reference_rows(REFERENCE)
        cases = [
            rows[1:],
            [dict(rows[0], raw_text_sha256=rows[1]["raw_text_sha256"]), *rows[1:]],
            [dict(rows[0], raw_DDC="43"), *rows[1:]],
            [dict(rows[0], raw_text_sha256="not a hash"), *rows[1:]],
            [dict(rows[0], source_id="424"), *rows[1:]],
        ]
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder) / "reference.csv"
            for i, records in enumerate(cases):
                with self.subTest(case=i):
                    with writer(fixture, FIELDS) as table:
                        table.writerows(records)
                    with self.assertRaises(ValueError):
                        load_reviewed_labels(fixture)
