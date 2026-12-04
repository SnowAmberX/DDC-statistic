import unittest
from pathlib import Path

from ag_review import review
from build import HERE, build, draw, length_bands, rows, train_quotas


class FreezeTest(unittest.TestCase):
    def test_sampling_is_order_independent_and_covers_source_strata(self):
        pool = [
            {
                "work_id": str(i),
                "source_id": f"batch{i // 8}#sheet#{i}",
                "abstract": "science " * (1 + i % 4),
            }
            for i in range(24)
        ]
        cuts = length_bands(pool)
        pick, left = draw(pool, 12, "005", "common_test", cuts)
        self.assertEqual(pick, draw(pool[::-1], 12, "005", "common_test", cuts)[0])
        self.assertEqual(
            {r["work_id"] for r in left} & {r["work_id"] for r in pick}, set()
        )
        self.assertEqual(
            [
                sum(r["source_id"].startswith(f"batch{i}") for r in pick)
                for i in range(3)
            ],
            [4, 4, 4],
        )
        self.assertEqual(draw(left, len(left), "005", "original_train", cuts)[1], [])

    def test_partial_news_admission_reassigns_only_expansion_places(self):
        plan = list(rows(HERE / "approved_quotas.csv"))
        frozen_counts = list(
            rows(
                Path(__file__).resolve().parents[2]
                / "data/paper_40k_10k_v1/per_class.csv"
            )
        )
        capacity = {
            r["DDC"]: int(r["train"])
            - int(r["reviewed_ag500"])
            + int(r["unused_other"])
            for r in frozen_counts
        }
        for n in (0, 1, 17, 28):
            train = train_quotas(plan, capacity, n)
            self.assertEqual(sum(train.values()), 40000)
            self.assertEqual(train["500"], 22 + n)
            self.assertTrue(
                all(train[p["DDC文本"]] >= int(p["扩充前训练合计"]) for p in plan)
            )

    def test_missing_or_duplicate_decisions_cannot_authorize_news(self):
        with self.assertRaises(ValueError):
            review([], [{"work_id": "duplicate"}] * 28, {})

    def test_existing_destination_is_protected(self):
        with self.assertRaises(FileExistsError):
            build(HERE, HERE)
