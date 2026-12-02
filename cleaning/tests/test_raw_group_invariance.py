import itertools
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_groups import COMMON, group_documents
from test_raw_groups import Doc


class GroupInvarianceTests(unittest.TestCase):
    def partitions(self, docs):
        with tempfile.TemporaryDirectory() as work:
            groups, stats = group_documents(docs, Path(work))
        return sorted(
            (tuple(sorted(docs[i].uid for i in g)), r) for g, r in groups
        ), stats

    def test_all_title_aliases_participate_in_all_six_orders(self):
        body = "The arctic library keeps an original account of the journey along the northern passage near the island"
        a = Doc("A", "500", "Journeys over the ice", body)
        b = Doc("B", "500", "Guide to the northern passage", body)
        c = Doc(
            "C",
            "600",
            "The guide to the northern passage",
            body.replace("island", "glacier"),
        )
        outputs = [
            self.partitions(order) for order in itertools.permutations((a, b, c))
        ]
        self.assertTrue(all(result == outputs[0] for result in outputs))
        self.assertEqual(outputs[0][0], [(("A", "B", "C"), "同层异码")])

    def test_common_wire_lead_with_agency_prefix_is_removed(self):
        lead = "The international news desk prepared this general announcement for readers in many regions."
        stories = [
            Doc(
                str(i),
                "500",
                f"Dispatch {i}",
                "Reuters - "
                + lead
                + " "
                + " ".join(f"story{i}word{j}" for j in range(12)),
            )
            for i in range(COMMON)
        ]
        groups, stats = self.partitions(stories)
        self.assertEqual(len(groups), len(stories))
        self.assertTrue(all(reason == "" for _, reason in groups))
        self.assertEqual(stats["移除共用句的唯一摘要数"], len(stories))
        self.assertNotIn("新闻首句相同", stats)

    def test_frequent_eight_word_anchor_requires_complete_short_passage(self):
        phrase = "cedar birch ash pine maple spruce larch alder"
        stories = [
            Doc(
                f"s{i}", "500", f"Dispatch {i}", f"start{i} {phrase} end{i}", f"wire{i}"
            )
            for i in range(COMMON)
        ]
        longer = Doc(
            "long",
            "500",
            "Composite forestry report",
            f"daily observations concern {phrase} but the second report reads {stories[1].abstract} finally",
            "wire-long",
        )
        groups, _ = self.partitions(stories + [longer])
        self.assertEqual(len(groups), len(stories))
        self.assertIn((("long", "s1"), ""), groups)
        self.assertTrue(all(not reason for _, reason in groups))

    def test_adaptation_family_requires_both_qualified_title_and_shared_plot(self):
        first = Doc(
            "one",
            "379",
            "Moby Dick (Treasury of Illustrated Classics)",
            "An adaptation of Herman Melville's classic novel about the ill-fated voyage of a whaling ship led by the fanatical Captain Ahab in search of the white whale that crippled him.",
        )
        second = Doc(
            "two",
            "745",
            "Moby Dick [adapted - Great Illustrated Classics]",
            "Retells the story of the ill-fated voyage of a whaling ship led by the fanatical Captain Ahab in search of the white whale that had crippled him.",
        )
        unrelated = Doc(
            "other",
            "813",
            "Moby Dick (graphic novel)",
            "A wide ranging illustrated account of vintage typography by a local type designer.",
        )
        groups, stats = self.partitions([first, second, unrelated])
        self.assertEqual(groups, [(("one", "two"), "同层异码"), (("other",), "")])
        self.assertEqual(stats["改编题名且共有长段情节"], 1)
