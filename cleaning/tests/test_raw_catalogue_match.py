import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_catalogue_match import (
    REVISION,
    CatalogueWitnessMatcher,
    catalogue_pair,
    collect_witness,
    digest,
    load_witnesses,
    verify_witnesses,
)


class RawCatalogueTests(unittest.TestCase):
    def test_new_revision_resolves_only_unique_verbatim_witness_in_same_table(self):
        path, sheet = "data/data_merge/input.xlsx", "books"
        row = SimpleNamespace(
            uid=f"{path}#{sheet}#17",
            path=path,
            sheet=sheet,
            raw_code="0",
            title="My Title  ",
            abstract='"My abstract."',
        )
        table = {
            row.uid: {
                "id": "7",
                "path": path,
                "sheet": sheet,
                "raw_code": "0",
                "title_sha256": digest(row.title),
                "abstract_sha256": digest(row.abstract),
                "blob": "old-blob",
            }
        }
        inventory = [
            {
                "path": path,
                "commit": "new-revision",
                "blob": "new-blob",
                "status": "已读",
            }
        ]

        def row_with(**changes):
            return SimpleNamespace(**{**vars(row), **changes})

        matcher = CatalogueWitnessMatcher(table, "new-revision")
        # A different record can occupy the original coordinate after an insert.
        self.assertIsNone(matcher.observe(row_with(title="Displaced")))
        for changes in (
            {"sheet": "other"},
            {"path": "another.xlsx"},
            {"raw_code": "000"},
            {"title": "My Title"},
            {"abstract": "My abstract."},
        ):
            self.assertIsNone(matcher.observe(row_with(**changes)))
        with self.assertRaisesRegex(ValueError, "missing"):
            matcher.verify(inventory)
        moved = row_with(uid=f"{path}#{sheet}#18")
        self.assertEqual(matcher.observe(moved), (7, "verbatim_relocated"))
        matcher.verify(inventory)
        self.assertEqual(matcher.resolved, {7: (row.title, row.abstract)})
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            matcher.observe(row_with(uid=f"{path}#{sheet}#20"))

        pinned = CatalogueWitnessMatcher(table, REVISION)
        self.assertIsNone(pinned.observe(moved))
        self.assertEqual(pinned.observe(row), (7, "verbatim"))
        with self.assertRaisesRegex(ValueError, "Git object"):
            pinned.verify([{**inventory[0], "commit": REVISION}])

    def test_full_pair_is_verbatim_including_spaces_and_quotes(self):
        uid = "data/data_merge/input.csv##17"
        ref = {
            uid: {
                "id": "1",
                "raw_code": "0",
                "path": "data/data_merge/input.csv",
                "title_sha256": digest("Title:"),
                "abstract_sha256": digest('"Foo.  Bar."'),
                "blob": "123",
            }
        }
        raw = SimpleNamespace(
            uid=uid, raw_code="0", title="Title:", abstract='"Foo.  Bar."'
        )
        resolved = {}
        collect_witness(raw, ref, resolved)
        self.assertEqual(resolved[1], catalogue_pair("Title:", '"Foo.  Bar."'))
        with self.assertRaises(ValueError):
            collect_witness(raw, ref, resolved)
        raw.abstract = "Foo. Bar."
        with self.assertRaises(ValueError):
            collect_witness(raw, ref, {})
        inventory = [
            {
                "path": "data/data_merge/input.csv",
                "status": "已读",
                "commit": REVISION,
                "blob": "123",
            }
        ]
        verify_witnesses(ref, resolved, inventory)
        with self.assertRaises(ValueError):
            verify_witnesses(ref, {}, inventory)
        with self.assertRaises(ValueError):
            verify_witnesses(ref, resolved, [{**inventory[0], "blob": "456"}])

    def test_each_curated_decision_has_a_verbatim_source(self):
        table = load_witnesses()
        self.assertEqual(len(table), 50)
        self.assertEqual({r["method"] for r in table.values()}, {"verbatim"})
        self.assertTrue(all(int(r["verbatim_matches"]) >= 1 for r in table.values()))
