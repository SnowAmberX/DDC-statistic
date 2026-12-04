import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_paratext import clean_description


class CatalogueParatextTests(unittest.TestCase):
    def test_preserves_blurb_after_controlled_catalogue_fields(self):
        original = "Juvenile Fiction. Juvenile Literature. Mystery. HTML:Three friends investigate the missing eagle. ."
        text, flags = clean_description(original)
        self.assertEqual(text, "Three friends investigate the missing eagle.")
        self.assertEqual(flags, ("移除目录主题与HTML格式标记",))

    def test_leading_or_trailing_tags_and_review_do_not_replace_subject_prose(self):
        self.assertEqual(
            clean_description(
                "HTML:This guide recounts ten journeys. . Religion & Spirituality. Nonfiction."
            )[0],
            "This guide recounts ten journeys.",
        )
        original = 'History. Nonfiction. "A thoughtful account." . HTML:This book studies the colony.'
        self.assertEqual(
            clean_description(original)[0],
            '"A thoughtful account." This book studies the colony.',
        )
        repeated = 'Juvenile Fiction. Humor (Fiction.) HTML:"A welcome surprise!" . HTML:The children take the bus. .'
        self.assertEqual(
            clean_description(repeated)[0],
            '"A welcome surprise!" The children take the bus.',
        )

    def test_narrative_mentions_of_genres_formats_or_presses_remain(self):
        for original in (
            "History. Nonfiction. Nothing else is known about its origin.",
            "The chapter discusses HTML: how a browser renders the page.",
            "HTML: The origin of markup as a document description language.",
            "The Princeton Legacy Library is the central subject of this book.",
            "A character asks, When will my order arrive?",
            "It describes how Forgotten Books publishes hundreds of thousands of books.",
        ):
            self.assertEqual(clean_description(original), (original, ()))

    def test_trims_complete_checkout_or_credit_only_and_is_idempotent(self):
        text = "The book investigates three important indigenous art traditions."
        stock = " US$83.03 US$99.99 You save US$16.96 Free delivery worldwide Available. Dispatched from the UK in 1 business day When will my order arrive? Product details"
        credit = "--BOOK JACKET.Title Summary field provided by Blackwell North America, Inc. All Rights Reserved"
        for original in (text + stock, text + credit):
            cleaned, flags = clean_description(original)
            self.assertEqual(cleaned, text)
            self.assertTrue(flags)
            self.assertEqual(clean_description(cleaned), (text, ()))
        self.assertEqual(
            clean_description(credit), ("", ("移除Blackwell书目摘要字段署名",))
        )
        retained = text + stock + " A further chapter explains the photographs."
        self.assertEqual(clean_description(retained), (retained, ()))
