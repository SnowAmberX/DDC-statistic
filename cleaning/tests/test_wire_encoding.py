import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wire_encoding import normalize_wire, wire_damage


class WireEncodingTests(unittest.TestCase):
    def test_news_entities_restore_punctuation_and_currency(self):
        self.assertEqual(
            normalize_wire("South Korea #39;s largest carmaker"),
            "South Korea's largest carmaker",
        )
        self.assertEqual(
            normalize_wire("A quot;new quot; plan for #36;136 billion"),
            'A "new " plan for $136 billion',
        )
        self.assertEqual(
            normalize_wire("39;Patience helped #39;"), "'Patience helped '"
        )
        self.assertEqual(
            normalize_wire("147;This #148; #151; costs pound;1"), "“This ” — costs £1"
        )
        self.assertEqual(normalize_wire("the table in lt;b gt;"), "the table in <b >")

    def test_literal_words_numbers_scripts_and_urls_are_preserved(self):
        s = "排名 39; two units cost $39; IPO price range; in C#39; use 3 < 4 and #8. https://ex.org/?x=amp;y=#39; `quot;`"
        self.assertEqual(normalize_wire(s), s)
        self.assertEqual(
            normalize_wire("39; the next figure is 6"), "39; the next figure is 6"
        )
        self.assertEqual(
            normalize_wire("a field; stamp; camp; hello;"),
            "a field; stamp; camp; hello;",
        )

    def test_irrecoverable_control_or_placeholder_is_flagged(self):
        for value in (
            "unidi #65533; matic",
            "world#x14;one",
            "#x81;",
            "&#xFFFD;",
            "Herv #195; #169; Gaymard",
            "bad \ufffd",
        ):
            self.assertTrue(wire_damage(value), value)
        for value in (
            "#146;s",
            "https://ex.org/#65533;",
            "`#x14;`",
            "#8211;",
            "#39;",
            "$65,533",
            "汉字",
        ):
            self.assertFalse(wire_damage(value), value)
