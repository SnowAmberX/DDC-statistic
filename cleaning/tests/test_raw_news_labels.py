import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_news_labels import (
    NewsLabelEvidence,
    conflict_keys,
    load_news_labels,
    presented,
)


class HistoricalNewsLabelsTests(unittest.TestCase):
    def test_formatting_equivalence_preserves_material_punctuation_and_field_boundaries(
        self,
    ):
        rows = [
            (11, "300", "332", "Industrial report", "Profit grew.  Sales rose."),
            (
                15,
                "300",
                "330",
                "INDUSTRIAL REPORT",
                "&lt;p&gt;Profit grew.\\ Sales rose.&lt;/p&gt;",
            ),
        ]
        evidence = NewsLabelEvidence(
            (("train", 11, 2), ("train", 15, 3)),
            ((11, "300", "332"), (15, "300", "330")),
            frozenset(conflict_keys(rows, lambda x: x).split()),
            frozenset(conflict_keys(rows, presented).split()),
        )
        self.assertEqual(
            evidence.conflict_kind("Industrial report", "Profit grew. Sales rose."),
            "presentation",
        )
        self.assertEqual(
            evidence.conflict_kind("Industrial report", "Profit grew! Sales rose."), ""
        )
        self.assertEqual(
            evidence.conflict_kind("Industrial", "report Profit grew. Sales rose."), ""
        )
        self.assertFalse(evidence.conflicting_verbatim)
        self.assertEqual(evidence.official_topics, ("Business", "Sci/Tech"))

    def test_broad_fingerprint_alone_cannot_raise_a_conflict(self):
        rows = [
            (4, "000", "005", "C++", "A reference manual"),
            (8, "600", "620", "C", "A reference manual"),
        ]
        self.assertEqual(conflict_keys(rows, presented), "")
        self.assertNotEqual(
            presented("Company <ABC> earned $10"), presented("Company <XYZ> earned $10")
        )

    def test_published_index_exposes_the_declared_field_and_original_coordinates(self):
        # Official AG row numbers start at one. Historical Excel has a header.
        evidence = load_news_labels()[("train", "3548")]
        self.assertEqual(evidence.historical_codes, ("000", "332"))
        self.assertEqual(evidence.historical_rows, (3549, 4021))
        self.assertEqual(evidence.official_topics, ("Business", "Sci/Tech"))
        self.assertTrue(evidence.conflicting_presentation)


if __name__ == "__main__":
    unittest.main()
