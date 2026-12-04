import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raw_groups import COMMON, group_documents


@dataclass
class Doc:
    uid: str
    code: str
    title: str
    abstract: str
    ag_key: str = ""
    special: str = ""


class RawGroupingTests(unittest.TestCase):
    def test_multiple_candidate_anchors_are_stable_across_python_hash_seeds(self):
        # The short passages occur in this order inside the long work. Matching
        # the held-out second passage changes how later matches get classified.
        program = """
import json, sys
from pathlib import Path
from types import SimpleNamespace
from raw_groups import group_documents
a = "Cedar birch ash pine maple spruce larch alder willow elm"
b = "Copper nickel zinc gold silver iron tin lead cobalt platinum"
docs = [SimpleNamespace(uid=str(i), code='500', title=title, abstract=text,
                        ag_key='', special=holdout)
        for i, (title, text, holdout) in enumerate([
            ('Notes on the forest: local trees', a, ''),
            ('Descriptions of metals: common ores', b, 'case-1'),
            ('Survey of these sites: collected observations', a + ' ' + b, '')])]
print(json.dumps(group_documents(docs, Path(sys.argv[1])), ensure_ascii=False))
"""
        source = str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as tmp:
            outputs = [
                subprocess.check_output(
                    [sys.executable, "-c", program, tmp],
                    env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": source},
                )
                for seed in ("1", "3", "17", "42")
            ]
        self.assertEqual(len(set(outputs)), 1)
        self.assertEqual(
            json.loads(outputs[0])[0],
            [[[0], "异题近似摘要待核"], [[1, 2], "专项关联"]],
        )

    def group(self, *docs):
        with tempfile.TemporaryDirectory() as tmp:
            groups, counts = group_documents(docs, Path(tmp))
        self.assertEqual(
            sorted(i for members, _ in groups for i in members), list(range(len(docs)))
        )
        self.assertEqual(counts["作品组数"], len(groups))
        return groups, counts

    def test_shallow_annotations_keep_depth_and_can_connect_rows(self):
        a = Doc("batch:1", "0", "Design notes", "A description of the early database.")
        b = replace(a, uid="batch:2", code="00")
        c = replace(b, uid="batch:3", code="005")
        groups, _ = self.group(
            a, b, c, Doc("shallow", "2", "Another title", "Other text.")
        )
        self.assertEqual(groups, [([0, 1, 2], ""), ([3], "仅浅层")])
        self.assertEqual(
            self.group(a, replace(c, code="123"))[0], [([0, 1], "跨层不一致")]
        )
        self.assertEqual(
            self.group(c, replace(c, code="006"))[0], [([0, 1], "同层异码")]
        )

    def test_special_aliases_join_without_prior_split_or_label_priority(self):
        a = Doc("catalogue:1", "", "First title", "Book about a sailor.", special="24")
        b = Doc(
            "catalogue:2",
            "813",
            "Different catalogue title",
            "Different synopsis.",
            special="24",
        )
        c = replace(b, uid="new:379", special="", code="823")
        self.assertEqual(self.group(a, b, c)[0], [([0, 1, 2], "专项关联")])
        self.assertEqual(self.group(a)[0], [([0], "专项关联")])

    def test_exact_ag_source_and_raw_source_coordinates_link_transitively(self):
        a = Doc(
            "batch:1",
            "796",
            "Olympic gold",
            "The winner crossed the line.",
            ag_key="train#19",
        )
        b = Doc(
            "batch:2",
            "796",
            "Victory",
            "Another rendering of this wire story.",
            ag_key="train#19",
        )
        c = Doc(
            "batch:2", "320", "Third version", "Different display of the same raw row."
        )
        self.assertEqual(self.group(a, b, c)[0], [([0, 1, 2], "同层异码")])

    def test_compact_combined_fingerprint_tolerates_changes_in_field_boundaries(self):
        a = Doc(
            "1",
            "005",
            "Versioned software releases",
            "Support reliable upgrades across a large number of independent devices.",
        )
        b = replace(
            a,
            uid="2",
            title="Versioned software",
            abstract="Releases support reliable upgrades across a large number of independent devices.",
        )
        self.assertEqual(self.group(a, b)[0], [([0, 1], "")])

    def test_same_title_with_independent_descriptions_is_quarantined(self):
        a = Doc("1", "813", "Homecoming", "One family returns to an island.")
        b = replace(
            a, uid="2", abstract="A science fiction adventure on an uncharted planet."
        )
        self.assertEqual(self.group(a, b)[0], [([0, 1], "同题独立摘要待核")])

    def test_exact_abstract_links_variants_and_short_news_reports(self):
        core = "American swimmer Michael Phelps won the butterfly final in record time in Athens."
        a = Doc("one", "796", "Phelps today", core, "train#1")
        b = Doc(
            "two",
            "320",
            "Crocker beaten to gold",
            "ATHENS -- " + core + " He celebrated with his team.",
            "train#2",
        )
        self.assertEqual(self.group(a, b)[0], [([0, 1], "同层异码")])

    def test_news_lead_and_five_word_containment_work_on_long_records(self):
        core = " ".join(f"substance{i}" for i in range(35))
        a = Doc("1", "500", "Revised energy report", core + " ended.", "train#51")
        b = Doc(
            "2",
            "500",
            "Study follows several sites",
            "agency notes " + core + " concluded.",
            "train#61",
        )
        groups, counts = self.group(a, b)
        self.assertEqual(groups, [([0, 1], "")])
        self.assertEqual(counts["五词片段近重复"], 1)
        head = "The researchers announced a rare discovery after a long observation in southern Chile."
        c = replace(a, abstract=head + " Their first report lists new findings.")
        d = replace(
            b,
            abstract="Reuters - " + head + " Another correspondent shared this report.",
        )
        self.assertEqual(self.group(c, d)[1]["新闻首句相同"], 1)

    def test_agency_title_variant_with_same_wire_text_and_small_edits(self):
        a = Doc(
            "a",
            "332",
            "Markets rebound on news from European banks",
            "Investors in several European countries bought shares after the bank announced the final plan yesterday morning.",
            "train#1",
        )
        b = Doc(
            "b",
            "330",
            "Markets rebound on news from European banks (AP)",
            "Investors in several European countries bought shares after the bank announced a revised plan Friday morning.",
            "train#2",
        )
        groups, counts = self.group(a, b)
        self.assertEqual(groups, [([0, 1], "同层异码")])
        self.assertEqual(counts["题名变体且摘要词序相近"], 1)

    def test_different_titles_with_short_generic_summary_are_isolated(self):
        a = Doc(
            "a", "900", "New England history", "With illustrations and a bibliography."
        )
        b = replace(a, uid="b", title="Roman territory")
        self.assertEqual(self.group(a, b)[0], [([0, 1], "异题短摘要待核")])

    def test_common_template_does_not_create_a_large_work(self):
        boiler = "This publication forms part of an educational series offered to readers in many countries."
        docs = [
            Doc(
                str(i),
                "500",
                f"Volume {i}",
                boiler + " " + " ".join(f"topic{i}word{j}" for j in range(12)),
            )
            for i in range(COMMON + 1)
        ]
        groups, stats = self.group(*docs)
        self.assertEqual(len(groups), len(docs))
        self.assertTrue(all(not reason for _, reason in groups))
        self.assertEqual(stats["高频句式数"], 1)

    def test_mass_reused_abstract_is_isolated_without_connecting_unrelated_titles(self):
        docs = [
            Doc(
                str(i),
                "500",
                f"Work {i}",
                "The library offers new material for use in classrooms.",
            )
            for i in range(COMMON + 1)
        ]
        groups, _ = self.group(*docs)
        self.assertEqual(len(groups), len(docs))
        self.assertTrue(all(reason == "高频共用摘要" for _, reason in groups))

    def test_empty_input_is_valid_and_malformed_label_fails_explicitly(self):
        self.assertEqual(self.group()[0], [])
        with self.assertRaisesRegex(ValueError, "非法原始 DDC"):
            self.group(Doc("bad:1", "5.3", "Title", "Contains a description."))
