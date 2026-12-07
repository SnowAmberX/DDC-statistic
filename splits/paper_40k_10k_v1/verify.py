"""Verify the frozen files and check source identity and leakage independently of sampling."""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from build import FROZEN, HERE, RELEASE, ROOT, WORK_FIELDS, digest, require, rows

sys.path.insert(0, str(ROOT / "cleaning"))
from records import norm
from subtitles import subtitle_quarantine


def fingerprint(text):
    return hashlib.sha256(norm(text).encode()).digest()


def verify(output, corpus, near=False):
    require(
        digest(output / "manifest.json")
        == (HERE / "manifest.sha256").read_text().strip(),
        "Frozen manifest hash differs",
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    require(
        set(p.name for p in output.iterdir())
        == set(manifest["output_sha256"]) | {"manifest.json"},
        "Unexpected release file list",
    )
    require(
        digest(corpus / "manifest.json") == manifest["clean_manifest_sha256"],
        "Unexpected clean source snapshot",
    )
    for directory, hashes in (
        (HERE, manifest["build_inputs_sha256"]),
        (output, manifest["output_sha256"]),
    ):
        for name, expected in hashes.items():
            require(digest(directory / name) == expected, f"Changed file {name}")
    source_manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    for name in (
        "works.csv.gz",
        "group_members.csv.gz",
        "catalogue_verified.csv",
        "review_source_links.csv.gz",
    ):
        require(
            digest(corpus / name, decoded=True)
            == source_manifest["output_content_sha256"][name],
            f"Changed source file {name}",
        )
    selected, split_of = {}, {}
    class_counts, stage_counts = Counter(), Counter()
    titles, abstracts, by_source = {}, {}, {}
    near_texts, near_groups = [], []

    def observe(split, title, body):
        for value, registry in ((title, titles), (body, abstracts)):
            require(
                registry.setdefault(fingerprint(value), split) == split,
                f"Normalized text collision across partitions at {title!r}",
            )
        if near:
            near_texts.append(norm(body))
            near_groups.append(split)

    for split in ("train", "test"):
        distribution = Counter()
        for r in rows(output / f"{split}.csv"):
            wid, sid, code = r["work_id"], r["source_id"], r["DDC"]
            require(
                list(r) == WORK_FIELDS and wid not in selected and sid not in by_source,
                f"Duplicate or malformed work {wid}",
            )
            require(split != "test" or r["source"] == "other", "AG News in main test")
            selected[wid], split_of[wid], by_source[sid] = r, split, wid
            observe(split, r["Title"], r["abstract"])
            class_counts[code, split] += 1
            distribution[r["source"]] += 1
        require(
            distribution == manifest["splits"][split]["sources"],
            f"Incorrect {split} source counts",
        )
    catalogue = list(rows(corpus / "catalogue_verified.csv"))
    require(len(catalogue) == 26, "Incomplete special set")
    for r in catalogue:
        observe("catalogue", r["Title"], r["description"])
    quarantine = subtitle_quarantine(rows(corpus / "works.csv.gz"), catalogue)
    ledger = list(rows(output / "subtitle_quarantine.csv"))
    require(
        {r["work_id"]: r["normalized_main_title"] for r in ledger} == quarantine
        and len(ledger) == len(quarantine) == manifest["subtitle_quarantine_works"],
        "Incomplete subtitle quarantine ledger",
    )
    require(quarantine.keys().isdisjoint(selected), "Unresolved subtitle variant selected")
    seen = set()
    other, blocked = Counter(), Counter()
    for r in rows(corpus / "works.csv.gz"):
        wid = r["work_id"]
        if r["source"] == "other":
            other[r["DDC"]] += 1
            if wid in quarantine:
                blocked[r["DDC"]] += 1
        if wid in selected:
            require(
                selected[wid] == r and wid not in seen, f"Source row changed for {wid}"
            )
            seen.add(wid)
    require(seen == selected.keys(), "Missing source works")

    reviewed_sources = {
        r["source_id"] for r in rows(corpus / "review_source_links.csv.gz")
    }
    representatives = set()
    for r in rows(corpus / "group_members.csv.gz"):
        wid = r["work_id"]
        if wid in selected:
            require(
                r["decision"] == "eligible" and r["source_id"] not in reviewed_sources,
                f"Quarantined or catalogue-associated member in selected group {wid}",
            )
            if r["representative"] == "1":
                require(
                    by_source.get(r["source_id"]) == wid and wid not in representatives,
                    f"Wrong original source representative for {wid}",
                )
                representatives.add(wid)
    require(
        representatives == selected.keys(), "Missing original source representative"
    )

    assignments = set()
    for r in rows(output / "assignments.csv"):
        wid, code, split, stage = (
            r[k] for k in ("work_id", "DDC", "split", "selection_stage")
        )
        require(
            wid not in assignments
            and split_of.get(wid) == split
            and selected[wid]["DDC"] == code,
            f"Assignment mismatch for {wid}",
        )
        require(
            (stage == "common_test") == (split == "test")
            and (stage == "reviewed_ag500") == (selected[wid]["source"] == "AG News"),
            f"Incorrect stage for {wid}",
        )
        assignments.add(wid)
        stage_counts[code, stage] += 1
    require(assignments == selected.keys(), "Incomplete assignment ledger")
    for p, c in zip(
        rows(HERE / "approved_quotas.csv"), rows(output / "per_class.csv"), strict=True
    ):
        code = c["DDC"]
        require(
            code == p["DDC文本"]
            and int(c["common_test"])
            == int(p["共同测试配额"])
            == class_counts[code, "test"]
            and int(c["train"]) == class_counts[code, "train"]
            and int(c["quarantined_other"]) == blocked[code]
            and int(c["unused_other"]) >= 0
            and int(c["unused_other"]) + blocked[code] + int(c["train"])
            + int(c["common_test"]) - int(c["reviewed_ag500"]) == other[code],
            f"Class quota differs for {code}",
        )
        for stage in manifest["selection_stages"]:
            require(
                int(c[stage]) == stage_counts[code, stage],
                f"Stage counts differ for {code}",
            )
    require(
        sum(class_counts[c, "train"] for c in other) == 40000
        and sum(class_counts[c, "test"] for c in other) == 10000
        and sum(n for (_, s), n in stage_counts.items() if s == "original_train") == 35351
        and sum(n for (_, s), n in stage_counts.items() if s == "folded_validation") == 3000,
        "Global split or baseline training totals differ",
    )
    news = {wid for wid, r in selected.items() if r["source"] == "AG News"}
    reviewed = list(rows(output / "ag500_review.csv"))
    require(
        len(reviewed) == 28
        and news == {r["work_id"] for r in reviewed if r["decision"] == "include"}
        and all(split_of[w] == "train" and selected[w]["DDC"] == "500" for w in news),
        "AG News admission differs from item-level review",
    )
    if near:
        from raw_groups import five_word_pairs

        with tempfile.TemporaryDirectory() as tmp:
            for a, b in five_word_pairs(near_texts, Path(tmp)):
                require(
                    near_groups[a] == near_groups[b],
                    "Cross-partition near-duplicate abstract",
                )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=FROZEN)
    parser.add_argument("--corpus", type=Path, default=RELEASE)
    parser.add_argument(
        "--near", action="store_true", help="Also check five-word overlap with C++17"
    )
    args = parser.parse_args()
    verify(args.release, args.corpus, args.near)
    print(
        "Verified 40,000 training works, 10,000 common test works and 26 reserved catalogue works."
    )
