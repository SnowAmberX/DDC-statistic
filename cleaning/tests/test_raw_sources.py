import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_sources import iter_source_rows


class RawSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.inputs = self.repo / "data" / "data_merge"
        self.inputs.mkdir(parents=True)
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.check_output(
            [
                "git",
                "-C",
                str(self.repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                *args,
            ],
            text=True,
        ).strip()

    def file(self, name, rows):
        with (self.inputs / name).open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)

    def snapshot(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def run_import(self, snap):
        inventory = []
        rows = list(iter_source_rows(self.repo, snap, self.base / "work", inventory))
        json.dumps(inventory)
        return rows, inventory

    def test_git_snapshot_matches_named_fields_and_accounts_for_every_file(self):
        cols = ["abstract", "remark", "Title", "mds_code", "bookid"]
        self.file(
            "book_descriptions_all.csv",
            [
                cols,
                ["X\nY", "", "Book", "005", 9],
                ["Z", "ai-generated", "AI", "002", 10],
            ],
        )
        self.file("book_discriptions_all82.csv", [cols, ["Z", "", "B", "1", 11]])
        (self.inputs / "lid.176.ftz").write_bytes(b"x")
        (self.inputs.parent / "merged_dedup_all3cols_clean.xlsx").write_bytes(b"x")
        snap = self.snapshot()
        self.file("book_descriptions_all.csv", [cols])
        rows, inventory = self.run_import(snap)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            (rows[0].code, rows[0].title, rows[0].abstract, rows[0].row),
            ("005", "Book", "X\nY", 2),
        )
        self.assertIn("AI", rows[1].error)
        self.assertEqual(rows[2].raw_code, "1")
        self.assertEqual(rows[2].code, "")
        self.assertIn("80–83", rows[2].error)
        self.assertEqual(len({r.uid for r in rows}), 3)
        self.assertEqual(
            [i["rows"] for i in inventory if i["status"] == "已读"], [2, 1]
        )
        self.assertEqual(
            {i["role"] for i in inventory if i["status"] == "跳过"},
            {"语言识别模型", "上游合并派生表"},
        )

    def test_visible_excel_width_and_declared_annotation_depth(self):
        wb = Workbook()
        sh = wb.active
        sh.title = "上"
        sh.append(["Title", "DDC", "description"])
        sh.append(["formatted", 3, "text"])
        sh["B2"].number_format = "000"
        sh.append(["unknown width", 3, "text"])
        sh.append(["=A2", "003", "text"])
        sh = wb.create_sheet("下")
        sh.append(["description", "DDC", "Title"])
        sh.append(["other text", "009", "other work"])
        wb.save(self.inputs / "0-49.xlsx")
        wb.close()
        wb = Workbook()
        wb.active.append(["Title", "DDC-L2", "Abstract"])
        wb.active.append(["coarse", "080", "known"])
        wb.active.append(["conflict", "083", "unknown"])
        wb.save(self.inputs / "Lib_Dataset_Level2_27Nov25_final.xlsx")
        wb.close()
        rows, inventory = self.run_import(self.snapshot())
        self.assertEqual(
            (rows[0].raw_code, rows[0].code, rows[0].depth), ("3", "003", 3)
        )
        self.assertIn("短码", rows[1].error)
        self.assertIn("非文本或错误", rows[2].error)
        self.assertEqual((rows[3].sheet, rows[3].row, rows[3].code), ("下", 2, "009"))
        self.assertEqual(
            (rows[4].raw_code, rows[4].code, rows[4].depth, rows[4].error),
            ("080", "08", 2, ""),
        )
        self.assertIn("声明层级", rows[5].error)
        self.assertEqual(len(inventory[0]["sheets"]), 2)

    def test_missing_and_ambiguous_fields_remain_in_quarantine(self):
        self.file(
            "book_descriptions_all.csv",
            [["DDC", "mds_code", "Title", "remark"], ["005", "500", "t", "", "extra"]],
        )
        rows, inventory = self.run_import(self.snapshot())
        self.assertIn("表头重复映射:code", rows[0].error)
        self.assertIn("缺少表头:abstract", rows[0].error)
        self.assertIn("记录列数与表头不符", rows[0].error)
        self.assertEqual(inventory[0]["eligible"], 0)

    def test_identical_blob_is_inventoried_once_per_path(self):
        for name in ("book_descriptions_all.csv", "book_descriptions_all2.csv"):
            self.file(
                name, [["DDC", "title", "description"], ["005", "title", "abstract"]]
            )
        rows, inventory = self.run_import(self.snapshot())
        self.assertEqual(len(rows), 1)
        self.assertEqual(inventory[1]["duplicate_of"], inventory[0]["path"])
        self.assertEqual(inventory[1]["rows"], 1)

    def test_invalid_bytes_fail_explicitly(self):
        (self.inputs / "book_descriptions_all.csv").write_bytes(
            b"DDC,Title,description\n005,t,\xff"
        )
        inventory = []
        with self.assertRaisesRegex(ValueError, "Cannot read upstream source"):
            list(
                iter_source_rows(
                    self.repo, self.snapshot(), self.base / "work", inventory
                )
            )
        self.assertEqual(inventory[0]["status"], "解析失败")


if __name__ == "__main__":
    unittest.main()
