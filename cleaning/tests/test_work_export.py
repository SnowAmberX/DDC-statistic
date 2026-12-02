import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build import WORK_FIELDS, Document, export_works
from records import reader, writer


class WorkExportTest(unittest.TestCase):
    def test_exports_all_eligible_sources_and_keeps_review_groups_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            docs = [
                Document(
                    str(i), "005", f"Title {i}", f"Body {i}", identity=bytes([i]) * 32
                )
                for i in range(7)
            ]
            docs[1].ag_key = "test:1"
            docs[3].code = "999"
            docs[4].special = "reviewed"
            groups = [
                ([0, 1], ""),
                ([2], ""),
                ([3], ""),
                ([4], "专项关联"),
                ([5], ""),
                ([6], ""),
            ]
            fields = ["anchor_sha256", "work_id"]
            with writer(root / "work_id_aliases.csv.gz", fields) as table:
                table.writerow(
                    {"anchor_sha256": docs[0].identity.hex(), "work_id": "stable-id"}
                )
            with writer(root / "unresolved_groups.csv", fields + ["reason"]) as table:
                table.writerow(
                    {
                        "anchor_sha256": docs[5].identity.hex(),
                        "work_id": "W2" + docs[5].identity.hex(),
                        "reason": "held",
                    }
                )
            with writer(root / "sections.csv", ["DDC", "label"]) as table:
                table.writerow({"DDC": "005", "label": "Computer programming"})
            with (
                patch("build.REFERENCE", root),
                patch("build.group_documents", return_value=(groups, {})),
            ):
                summary = export_works(
                    docs, 0, {}, {"005"}, root, root, {"6": "label conflict"}
                )
            self.assertEqual(summary["works_by_source"], {"AG News": 1, "other": 1})
            with reader(root / "works.csv.gz") as table:
                self.assertEqual(tuple(table.fieldnames), WORK_FIELDS)
                self.assertEqual(
                    [(r["work_id"], r["source_id"], r["DDC"]) for r in table],
                    [
                        ("stable-id", "1", "005"),
                        ("W2" + docs[2].identity.hex(), "2", "005"),
                    ],
                )
            with reader(root / "group_members.csv.gz") as table:
                members = {r["source_id"]: r for r in table}
            self.assertEqual(
                {sid for sid, r in members.items() if r["representative"] == "1"},
                {"1", "2"},
            )
            self.assertEqual(
                {
                    sid: r["reason"]
                    for sid, r in members.items()
                    if r["decision"] == "quarantine"
                },
                {
                    "3": "评测标签映射缺失",
                    "4": "专项关联",
                    "5": "held",
                    "6": "label conflict",
                },
            )
