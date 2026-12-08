"""Unit and regression tests for paper_40k_10k_v1 preprocessing, family isolation, OOD, and verify gates."""

import unittest

from unittest.mock import patch

import verify as split_verify
from build import (
    GLOBAL_OOD_FILES,
    compute_train_quotas,
    draw_families,
    length_bands,
    select_ood_sources,
)
from families import build_families, strip_boilerplate_sentences
from preprocess import (
    has_glued_long_token,
    inspect_quality,
    is_author_bio,
    is_hard_truncated,
    principal_title_key,
    repair_glued_text,
    strip_series_suffix,
)


class PreprocessTests(unittest.TestCase):
    def test_strip_series_suffix_handles_nested_fullwidth_edition_and_mismatched(self):
        self.assertEqual(
            strip_series_suffix(
                "Simulation Modeling and Analysis (McGraw Hill Series (Vol. 2))"
            ),
            "Simulation Modeling and Analysis",
        )
        self.assertEqual(
            strip_series_suffix("A Year on the Farm （DK Readers: Level 1） [Paperback]"),
            "A Year on the Farm",
        )
        self.assertEqual(
            strip_series_suffix("A Guide Book of United States Coins, 58th Edition"),
            "A Guide Book of United States Coins",
        )
        # Mismatched brackets must NOT be stripped.
        self.assertEqual(strip_series_suffix("Foo [Series)"), "Foo [Series)")
        # Purely parenthetical title is preserved.
        self.assertEqual(strip_series_suffix("(Untitled)"), "(Untitled)")

    def test_principal_title_key_strips_colon_subtitles_and_leading_articles(self):
        self.assertEqual(
            principal_title_key("Untying Things Together: Philosophy, Literature, and Life"),
            "untying things together",
        )
        self.assertEqual(
            principal_title_key("The Zoroastrian Diaspora: Religion and Migration"),
            "zoroastrian diaspora",
        )

    def test_repair_glued_text_fixes_two_letter_starters_quotes_and_protects_brands(self):
        # Must fix 2-letter starters, standalone I, and closing quote boundaries.
        repaired, fixes = repair_glued_text(
            'Check yourself.He said "Done.I left."Next came funds.To win, right.It works.Look at changes."This is fine.'
        )
        self.assertEqual(
            repaired,
            'Check yourself. He said "Done. I left." Next came funds. To win, right. It works. Look at changes." This is fine.',
        )
        self.assertGreaterEqual(fixes, 6)

        # Must protect brands, multi-dot code identifiers, domains, and abbreviations.
        protected = "Bright.Bazaar and Hello!Lucky use System.Threading.Tasks on example.Cloud and e.g.This stays."
        rep2, fixes2 = repair_glued_text(protected)
        self.assertEqual(rep2, protected)
        self.assertEqual(fixes2, 0)

    def test_author_bio_detector_avoids_long_synopsis_false_positives(self):
        # Pure author bio -> True
        pure_bio = (
            "Paul Karr is a freelance travel writer and the author of ten guidebooks. "
            "He lives in Maine with his family."
        )
        self.assertTrue(is_author_bio(pure_bio))

        # Long book synopsis with 2 bio sentences at the end (like The Essential Jung) -> False
        long_synopsis = (
            " ".join(f"Sentence number {i} discusses Jungian archetypes and clinical psychology." for i in range(10))
            + " Anthony Storr is the author of several books on psychiatry. He lives in Oxford."
        )
        self.assertFalse(is_author_bio(long_synopsis))

        # Mid-abstract About the author -> flagged as mixed_author_bio, NOT author_bio
        mixed = (
            "An accessible history of economic thought across three centuries of global trade. "
            "About the author: Jane Doe is a professor of economics."
        )
        flags = inspect_quality("Economic History", mixed)
        self.assertNotIn("author_bio", flags)
        self.assertIn("mixed_author_bio", flags)

    def test_hard_truncation_and_ellipsis_and_glued_token(self):
        self.assertTrue(is_hard_truncated("This guide explains patent protection for"))
        self.assertTrue(is_hard_truncated("A" * 598))
        self.assertFalse(is_hard_truncated("A complete book summary ending cleanly."))
        self.assertIn("hard_truncation", inspect_quality("Guide", "Explains source of"))
        self.assertIn("trailing_ellipsis", inspect_quality("Title", "Ends abruptly..."))
        self.assertTrue(has_glued_long_token("SuperLongConcatenatedBookDescriptionWord"))


class FamilyIsolationTests(unittest.TestCase):
    def test_colon_subtitle_and_edition_regressions_share_family_id(self):
        # Regression for Untying Things Together (colon subtitle) & Coins 34th/58th ed
        records = [
            {
                "work_id": "W1",
                "DDC": "140",
                "Title": "Untying things together",
                "abstract": "Eric Santner explores Freud and modern philosophy in depth.",
            },
            {
                "work_id": "W2",
                "DDC": "140",
                "Title": "Untying Things Together: Philosophy, Literature, and Psychoanalysis",
                "abstract": "A study of Eric Santner and Freud in contemporary theory.",
            },
            {
                "work_id": "W3",
                "DDC": "737",
                "Title": "A Guide Book of United States Coins, 34th Edition",
                "abstract": "Official red book pricing guide for American coins and tokens.",
            },
            {
                "work_id": "W4",
                "DDC": "737",
                "Title": "A Guide Book of United States Coins, 58th Edition",
                "abstract": "Updated official red book pricing guide for American coins.",
            },
        ]
        family_of, _, _ = build_families(records, [])
        self.assertEqual(family_of["W1"], family_of["W2"])
        self.assertEqual(family_of["W3"], family_of["W4"])

    def test_leading_article_bare_principal_title_shares_family_id(self):
        # Regression for leading-article bare titles (The Spanish Holocaust, Tremulous Hand)
        records = [
            {
                "work_id": "W1",
                "DDC": "946",
                "Title": "The Spanish holocaust",
                "abstract": "Paul Preston documents repression during the Spanish Civil War.",
            },
            {
                "work_id": "W2",
                "DDC": "946",
                "Title": "The Spanish Holocaust: Inquisition and Extermination in Twentieth-Century Spain",
                "abstract": "A historical account of twentieth-century violence in Spain.",
            },
            {
                "work_id": "W3",
                "DDC": "429",
                "Title": "The tremulous hand of Worcester",
                "abstract": "A linguistic study of glosses in medieval English manuscripts.",
            },
            {
                "work_id": "W4",
                "DDC": "429",
                "Title": "The Tremulous Hand of Worcester: A Study of Old English in the Thirteenth Century",
                "abstract": "Examines thirteenth-century Old English annotations and scribes.",
            },
        ]
        family_of, _, _ = build_families(records, [])
        self.assertEqual(family_of["W1"], family_of["W2"])
        self.assertEqual(family_of["W3"], family_of["W4"])

    def test_cross_ddc_bare_title_and_minecraft_tier_b_regressions(self):
        # Regression 1: A Crack in Creation (572 vs 576) cross-DDC bare principal title
        # Regression 2: Beginner's Handbook (Minecraft) (794) vs Minecraft Essential Handbook (793)
        shared_mc = " ".join(f"craft{i}" for i in range(24))
        records = [
            {
                "work_id": "W1",
                "DDC": "572",
                "Title": "A crack in creation",
                "abstract": "Gene editing technology and its ethical implications for humanity.",
            },
            {
                "work_id": "W2",
                "DDC": "576",
                "Title": "A Crack in Creation: The New Power to Control Evolution",
                "abstract": "CRISPR discovery by Jennifer Doudna and Samuel Sternberg.",
            },
            {
                "work_id": "W3",
                "DDC": "794",
                "Title": "Beginner's Handbook (Minecraft)",
                "abstract": "Alpha intro. " + shared_mc + " End alpha one two three four.",
            },
            {
                "work_id": "W4",
                "DDC": "793",
                "Title": "Minecraft Essential Handbook",
                "abstract": "Beta intro. " + shared_mc + " End beta five six seven eight.",
            },
        ]
        family_of, _, _ = build_families(records, [])
        self.assertEqual(family_of["W1"], family_of["W2"])
        self.assertEqual(family_of["W3"], family_of["W4"])

    def test_shared_passage_tier_c_catches_distinct_titles_cross_ddc(self):
        # Distinct titles & long padding (~31% overlap < 50% 3-gram & 60% 4-gram) -> must hit shared_passage_8gram.
        shared = " ".join(f"fonttoken{i}" for i in range(25))
        pad_a = " ".join(f"alpha{i}" for i in range(55))
        pad_b = " ".join(f"beta{i}" for i in range(55))
        records = [
            {"work_id": "W1", "DDC": "744", "Title": "Graphic Design Specimen Alpha", "abstract": pad_a + " " + shared},
            {"work_id": "W2", "DDC": "452", "Title": "Italian Etymology Compendium Beta", "abstract": pad_b + " " + shared},
        ]
        family_of, _, audit = build_families(records, [])
        self.assertEqual(family_of["W1"], family_of["W2"])
        self.assertIn("shared_passage_8gram", audit[0]["reasons"])

    def test_boilerplate_stripping_prevents_template_chaining(self):
        boiler = "For more than seventy years Penguin has been the leading publisher of classic literature in the world."
        docs = [f"Unique plot about book {i} in city {i}. {boiler}" for i in range(15)]
        stripped = strip_boilerplate_sentences(docs)
        for s in stripped:
            self.assertNotIn("seventy years penguin", s)

    def test_tier_a_and_tier_b_independent_matching(self):
        # Tier B (3-gram >=15, >=50% containment) without 4-gram >=60%
        base = [f"tok{i}" for i in range(30)]
        # Keep first 18 tokens (~60% of 3-grams) and perturb every 4th token in tail
        other = base[:18] + [f"alt{i}" for i in range(12)]
        records = [
            {"work_id": "W1", "DDC": "510", "Title": "Alpha Math", "abstract": " ".join(base)},
            {"work_id": "W2", "DDC": "510", "Title": "Beta Math", "abstract": " ".join(other)},
        ]
        family_of, _, _ = build_families(records, [])
        self.assertEqual(family_of["W1"], family_of["W2"])

    def test_catalogue_anchor_marks_linked_series_variant(self):
        records = [
            {
                "work_id": "W1",
                "DDC": "530",
                "Title": "Principles of Quantum Mechanics (Oxford Classic Texts)",
                "abstract": "An introduction to quantum states, operators, and wave mechanics.",
            }
        ]
        catalogue = [
            {
                "作品ID": "C1",
                "DDC": "530",
                "Title": "Principles of Quantum Mechanics",
                "description": "Classic textbook on quantum mechanics.",
            }
        ]
        _, cat_linked, audit = build_families(records, catalogue)
        self.assertEqual(cat_linked, {"W1"})
        self.assertIn("catalogue_linked", audit[0]["reasons"])


class SplitLogicTests(unittest.TestCase):
    def test_draw_families_is_order_independent(self):
        reps = [
            {"work_id": f"W{i}", "source_id": f"batch{i % 3}#s#{i}", "abstract": "science " * (10 + i)}
            for i in range(20)
        ]
        meta = {r["work_id"]: {"family_id": f"F{i}"} for i, r in enumerate(reps)}
        cuts = length_bands(reps)
        pick1, left1 = draw_families(reps, 8, "005", "test_in_source", cuts, meta)
        pick2, _ = draw_families(reps[::-1], 8, "005", "test_in_source", cuts, meta)
        self.assertEqual([r["work_id"] for r in pick1], [r["work_id"] for r in pick2])
        self.assertEqual(len(pick1) + len(left1), 20)

    def test_select_ood_sources_respects_full_upstream_lineage(self):
        global_file = next(iter(GLOBAL_OOD_FILES))
        by_code = {
            "005": {f"F{i}": [{"work_id": f"W{i}"}] for i in range(20)},
            "006": {f"G{i}": [{"work_id": f"X{i}"}] for i in range(20)},
        }
        meta = {}
        for i in range(20):
            # Include non-representative upstream lineage for W19 to verify lineage-aware holdout.
            meta[f"W{i}"] = {
                "source_file": global_file if i < 3 else "file_main.csv",
                "all_source_files": frozenset(
                    {global_file, "file_main.csv"} if i in (0, 19) else ({global_file} if i < 3 else {"file_main.csv"})
                ),
            }
            meta[f"X{i}"] = {
                "source_file": "file_b.csv" if i < 4 else "file_a.csv",
                "all_source_files": frozenset({"file_b.csv"} if i < 4 else {"file_a.csv"}),
            }
        ood = select_ood_sources(by_code, {"005": 5, "006": 5}, meta)
        self.assertEqual(ood["005"], {global_file})
        self.assertEqual(ood["006"], {"file_b.csv"})

    def test_compute_train_quotas_hits_exact_40k(self):
        codes = [f"{i:03d}" for i in range(1000)]
        cap = {c: 60 if int(c) < 800 else 0 for c in codes}
        quotas = compute_train_quotas(codes, cap, ag500_count=1)
        self.assertEqual(sum(quotas.values()), 40000)
        self.assertGreaterEqual(quotas["500"], 1)


    def test_verify_rejects_injected_bad_quality_exception(self):
        if not (split_verify.FROZEN / "manifest.json").exists():
            self.skipTest("Frozen release not built yet")
        orig_rows = split_verify.rows

        def tampered_rows(path):
            mutated = False
            for r in orig_rows(path):
                if path.name == "assignments.csv" and not mutated and r["quality_flags"] == "":
                    r = dict(r, quality_exception="1")
                    mutated = True
                yield r

        with patch.object(split_verify, "rows", tampered_rows):
            with self.assertRaises(ValueError):
                split_verify.verify(
                    split_verify.FROZEN,
                    split_verify.RELEASE,
                    near=False,
                    check_manifest_pin=False,
                )


if __name__ == "__main__":
    unittest.main()
