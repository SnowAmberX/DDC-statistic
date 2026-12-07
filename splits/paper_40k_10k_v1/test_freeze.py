import unittest
from pathlib import Path

from ag_review import review
from build import HERE, build, draw, fit_training_places, length_bands, rows, train_quotas
from subtitles import subtitle_quarantine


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
            + int(r["quarantined_other"])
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

    def test_subtitle_variants_are_quarantined_across_sources_and_classes(self):
        works = [
            {"work_id": "a", "DDC": "523", "Title": "The end of everything", "abstract": "short"},
            {"work_id": "b", "DDC": "520", "Title": "The End of Everything: (Astrophysically Speaking)", "abstract": "different " * 300},
            {"work_id": "c", "Title": "Atlas：Volume I"},
            {"work_id": "d", "Title": "Atlas of the world"},
            {"work_id": "e", "Title": "An unrelated series: Volume I"},
            {"work_id": "f", "Title": "An unrelated series: Volume II"},
        ]
        catalogue = [{"Title": "Atlas / A. Author"}]
        expected = {"a": "end of everything", "b": "end of everything", "c": "atlas"}
        self.assertEqual(subtitle_quarantine(works, catalogue), expected)
        self.assertEqual(subtitle_quarantine(reversed(works), catalogue), expected)

    def test_only_unfillable_training_places_move(self):
        places = {
            "111": dict(original_train=3, folded_validation=2, additional_other=1, reviewed_ag500=0),
            "500": dict(original_train=2, folded_validation=1, additional_other=0, reviewed_ag500=1),
            "999": dict(original_train=6, folded_validation=0, additional_other=0, reviewed_ag500=0),
        }
        fit_training_places(places, {"111": 4, "500": 8, "999": 7})
        self.assertEqual(list(places["111"].values()), [3, 1, 0, 0])
        self.assertEqual(list(places["500"].values()), [2, 2, 1, 1])
        self.assertEqual(list(places["999"].values()), [6, 0, 0, 0])

    def test_existing_destination_is_protected(self):
        with self.assertRaises(FileExistsError):
            build(HERE, HERE)
