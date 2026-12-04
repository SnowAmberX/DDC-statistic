import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_paratext import WHOLE_DESCRIPTION_REPEAT, clean_description
from raw_text import TextCleaner

BODY = (
    "Enter the world of animals! In Animals, you'll find out about tiny insects, huge carnivores, "
    "scaly reptiles, and more. Photographs and illustrations show you animals in their natural habitats."
)


class WholeDescriptionRepeatTests(unittest.TestCase):
    def test_two_literal_halves_preserve_first_inflection_punctuation_and_spacing(self):
        first = BODY.replace("tiny insects", "tiny\tinsects")
        self.assertEqual(
            clean_description(first + "\n" + BODY), (first, (WHOLE_DESCRIPTION_REPEAT,))
        )
        self.assertEqual(clean_description(first), (first, ()))

    def test_four_copies_reach_a_fixed_point(self):
        self.assertEqual(
            clean_description(" ".join([BODY] * 4)), (BODY, (WHOLE_DESCRIPTION_REPEAT,))
        )
        self.assertEqual(
            clean_description(" ".join([BODY] * 3)), (" ".join([BODY] * 3), ())
        )

    def test_phrase_repeats_inside_narrative_or_unequal_copies_stay(self):
        for text in (
            "Opening context. " + BODY + " " + BODY,
            BODY + " " + BODY + " Last chapter.",
            BODY + " " + BODY.replace("insects,", "insects;"),
            BODY + " " + BODY.replace("Animals,", "animals,"),
            BODY + " " + BODY.replace("insects", "butterflies"),
            "The singer repeats go home, go home, go home. They finally leave.",
        ):
            with self.subTest(text=text):
                self.assertEqual(clean_description(text), (text, ()))

    def test_short_or_low_vocabulary_duplicates_and_symbol_lists_stay(self):
        words = BODY.split()
        for half in (
            " ".join(words[:19]),
            " ".join(["again"] * 40),
            " ".join(["!"] * 30),
        ):
            text = half + " " + half
            with self.subTest(half=half):
                self.assertEqual(clean_description(text), (text, ()))

    def test_other_provenance_edits_happen_first(self):
        text = "Juvenile Fiction. Juvenile Literature. HTML:" + BODY + " " + BODY
        self.assertEqual(
            clean_description(text),
            (BODY, ("移除目录主题与HTML格式标记", WHOLE_DESCRIPTION_REPEAT)),
        )


class ReviewedBiographyTests(unittest.TestCase):
    def test_only_reviewed_title_and_whole_biography_are_quarantined(self):
        biography = (
            "Hugh Ross (PhD, University of Toronto) is founder and president of "
            "Reasons to Believe (). He is the author of many books, including "
            "Improbable Planet, Navigating Genesis, and Why the Universe Is the Way "
            "It Is. An astronomer and a member of the pastoral staff of a church near "
            "Caltech, Ross has addressed students and faculty on over three hundred "
            "campuses in the United States and abroad on a wide variety of science- "
            "faith topics. From science conferences to churches to government and "
            "private research labs, Ross presents powerful evidence for a purpose- "
            "filled universe. He lives in the Los Angeles area."
        )
        cleaner = TextCleaner(
            SimpleNamespace(predict=lambda text, k: (["__label__en"], [1.0])), {}
        )
        title = "The Creator and the Cosmos"
        for name, body, expected in (
            (title, biography + " " + biography, True),
            (title, biography, True),
            (
                title,
                biography + " This volume compares competing cosmological models.",
                False,
            ),
            ("Life of Hugh Ross", biography, False),
        ):
            with self.subTest(title=name, body=body):
                row = SimpleNamespace(title=name, abstract=body, code="231")
                self.assertEqual(
                    "已核原始摘要仅含作者履历" in cleaner.process(row)[3], expected
                )
