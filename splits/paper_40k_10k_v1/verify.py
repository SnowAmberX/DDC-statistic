"""Verify the frozen release: hashes, semantic ledgers, full-lineage OOD, quality & leak gates."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from build import (
    FROZEN,
    GLOBAL_OOD_FILES,
    GOLD_AUDIT_SIZE,
    HERE,
    RELEASE,
    TARGET_TEST,
    TARGET_TRAIN,
    TARGET_VAL,
    WORK_FIELDS,
    digest,
    require,
    rows,
    source_file_from_sid,
    source_file_of,
    tail_bucket,
)
from families import (
    MAX_SERIES_BUCKET,
    NEAR_TIERS,
    _title_tokens_close,
    abstract_overlap_signal,
    find_boilerplate_sentences,
    run_near_pairs,
    strip_boilerplate_sentences,
)
from preprocess import (
    LEADING_ARTICLE,
    inspect_quality,
    norm,
    principal_title_key,
    repair_glued_text,
    strip_series_suffix,
)

VALID_STAGES = frozenset(
    {
        "common_test_in_source",
        "common_test_ood",
        "independent_val",
        "reviewed_ag500",
        "train_other",
    }
)


def fp(text: str) -> bytes:
    return hashlib.sha256(norm(text).encode("utf-8")).digest()


def verify(
    output: Path,
    corpus: Path,
    near: bool = True,
    check_manifest_pin: bool = True,
) -> dict:
    if check_manifest_pin:
        pin = (HERE / "manifest.sha256").read_text(encoding="utf-8").strip()
        require(digest(output / "manifest.json") == pin, "Frozen manifest hash differs")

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
    input_paths = {
        "build.py": HERE / "build.py",
        "families.py": HERE / "families.py",
        "preprocess.py": HERE / "preprocess.py",
        "near_match.cpp": HERE / "near_match.cpp",
        "approved_quotas.csv": HERE / "approved_quotas.csv",
        "ag500_decisions.csv": HERE / "ag500_decisions.csv",
        "ag_review.py": HERE / "ag_review.py",
    }
    for name, expected in manifest["build_inputs_sha256"].items():
        require(digest(input_paths[name]) == expected, f"Changed build input {name}")
    for name, expected in manifest["output_sha256"].items():
        require(digest(output / name) == expected, f"Changed output file {name}")

    source_manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    for name in (
        "works.csv.gz",
        "group_members.csv.gz",
        "catalogue_verified.csv",
        "review_source_links.csv.gz",
        "news_label_provenance.csv.gz",
    ):
        require(
            digest(corpus / name, decoded=True)
            == source_manifest["output_content_sha256"][name],
            f"Changed source file {name}",
        )

    selected: dict[str, dict] = {}
    split_of: dict[str, str] = {}
    by_source: dict[str, str] = {}
    class_counts: Counter = Counter()
    titles_reg: dict[bytes, str] = {}
    abstracts_reg: dict[bytes, str] = {}
    all_entries: list[tuple[str, str, str, str]] = []

    def observe(split: str, ddc: str, title: str, abstract: str) -> None:
        for val, reg in ((title, titles_reg), (abstract, abstracts_reg)):
            require(
                reg.setdefault(fp(val), split) == split,
                f"Normalized text collision across partitions at {title!r}",
            )
        all_entries.append((split, ddc, title, abstract))

    for split, expected_n in (
        ("train", TARGET_TRAIN),
        ("val", TARGET_VAL),
        ("test", TARGET_TEST),
    ):
        distribution: Counter = Counter()
        count = 0
        for r in rows(output / f"{split}.csv"):
            count += 1
            wid, sid, code = r["work_id"], r["source_id"], r["DDC"]
            require(
                list(r) == WORK_FIELDS and wid not in selected and sid not in by_source,
                f"Duplicate or malformed work {wid}",
            )
            require(split == "train" or r["source"] == "other", f"AG News in {split}")
            selected[wid], split_of[wid], by_source[sid] = r, split, wid
            observe(split, code, r["Title"], r["abstract"])
            class_counts[code, split] += 1
            distribution[r["source"]] += 1
        require(count == expected_n, f"Unexpected {split} count: {count}")
        require(
            distribution == manifest["splits"][split]["sources"],
            f"Incorrect {split} source counts",
        )

    catalogue = list(rows(corpus / "catalogue_verified.csv"))
    require(len(catalogue) == 26, "Incomplete catalogue set")
    for r in catalogue:
        observe("catalogue", r["DDC"], r["Title"], r["description"])

    # Verify every selected work matches repair_glued_text(source_work) exactly and record expected text_repaired.
    # Also collect full-corpus repaired abstracts to identify corpus-wide publisher boilerplate consistently.
    seen = set()
    expected_repaired: dict[str, int] = {}
    corpus_other_abstracts: list[str] = []
    for r in rows(corpus / "works.csv.gz"):
        wid = r["work_id"]
        if r["source"] == "other":
            rep_a, _ = repair_glued_text(r["abstract"])
            corpus_other_abstracts.append(rep_a)
        if wid in selected:
            exp_t, tf = repair_glued_text(r["Title"])
            exp_a, af = repair_glued_text(r["abstract"])
            expected_row = {
                "work_id": r["work_id"],
                "source_id": r["source_id"],
                "DDC": r["DDC"],
                "Title": exp_t,
                "abstract": exp_a,
                "source": r["source"],
            }
            require(
                selected[wid] == expected_row and wid not in seen,
                f"Source row mismatch after preprocessing for {wid}",
            )
            seen.add(wid)
            expected_repaired[wid] = int((tf + af) > 0)
    require(seen == selected.keys(), "Missing source works")

    # Load full upstream eligible source lineage from group_members.csv.gz for all selected works.
    train_val_lineage_code_sources: set[tuple[str, str]] = set()
    work_lineage_sources: dict[str, set[str]] = defaultdict(set)
    for r in rows(corpus / "group_members.csv.gz"):
        wid = r["work_id"]
        if wid in selected and r["decision"] == "eligible":
            sf = source_file_from_sid(r["source_id"])
            work_lineage_sources[wid].add(sf)
            if split_of[wid] in ("train", "val"):
                require(
                    sf not in GLOBAL_OOD_FILES,
                    f"Global OOD file {sf} leaked into {split_of[wid]} lineage for {wid}",
                )
                train_val_lineage_code_sources.add((selected[wid]["DDC"], sf))
    for wid, row in selected.items():
        sf = source_file_of(row)
        work_lineage_sources[wid].add(sf)
        if split_of[wid] in ("train", "val"):
            require(
                sf not in GLOBAL_OOD_FILES,
                f"Global OOD file {sf} leaked into {split_of[wid]} for {wid}",
            )
            train_val_lineage_code_sources.add((row["DDC"], sf))

    # Independently verify every column of assignments.csv.
    family_split: dict[str, str] = {}
    eval_families: set[str] = set()
    assignments_by_wid: dict[str, dict] = {}
    stage_counts: Counter = Counter()
    ood_by_code: Counter = Counter()
    in_by_code: Counter = Counter()

    for a in rows(output / "assignments.csv"):
        wid = a["work_id"]
        fid = a["family_id"]
        split = a["split"]
        code = a["DDC"]
        stage = a["selection_stage"]
        require(
            wid not in assignments_by_wid
            and split_of.get(wid) == split
            and selected[wid]["DDC"] == code
            and fid.startswith("F")
            and len(fid) == 17,
            f"Assignment mismatch for {wid}",
        )
        require(stage in VALID_STAGES, f"Invalid selection_stage {stage!r} for {wid}")
        require(
            a["ood_source"] in ("0", "1")
            and a["text_repaired"] in ("0", "1")
            and a["quality_exception"] in ("0", "1"),
            f"Invalid boolean flag in assignments for {wid}",
        )
        ood = int(a["ood_source"])
        repaired = int(a["text_repaired"])
        q_exc = int(a["quality_exception"])
        require(
            repaired == expected_repaired[wid],
            f"text_repaired mismatch for {wid}",
        )
        actual_flags = inspect_quality(selected[wid]["Title"], selected[wid]["abstract"])
        require(
            a["quality_flags"] == "|".join(actual_flags),
            f"quality_flags mismatch for {wid}: {a['quality_flags']!r} vs {actual_flags!r}",
        )
        require(
            family_split.setdefault(fid, split) == split,
            f"Family {fid} split across partitions",
        )
        if q_exc == 1:
            require(
                bool(actual_flags),
                f"quality_exception=1 with empty quality_flags for {wid}",
            )
        if split in ("val", "test"):
            require(fid not in eval_families, f"Multiple eval works from family {fid}")
            eval_families.add(fid)
            require("author_bio" not in actual_flags, f"author_bio leaked into {split}: {wid}")
            if actual_flags:
                require(
                    q_exc == 1,
                    f"Unmarked quality-flagged work in {split}: {wid} ({actual_flags})",
                )
        if ood == 1:
            require(
                split == "test" and stage == "common_test_ood",
                f"ood_source=1 with wrong split/stage: {wid}",
            )
            # Bidirectional full-lineage OOD check: NONE of the OOD work's eligible
            # upstream source files may appear in same-DDC train/val upstream lineage.
            for sf in work_lineage_sources[wid]:
                require(
                    (code, sf) not in train_val_lineage_code_sources,
                    f"OOD upstream lineage {(code, sf)} appeared in train/val lineage for {wid}",
                )
            ood_by_code[code] += 1
        elif split == "test":
            require(stage == "common_test_in_source", f"Invalid test stage for {wid}")
            in_by_code[code] += 1

        assignments_by_wid[wid] = a
        stage_counts[stage] += 1

    require(assignments_by_wid.keys() == selected.keys(), "Incomplete assignments ledger")
    require(
        dict(stage_counts) == manifest["selection_stages"],
        "selection_stages disagree with manifest",
    )

    # Verify per_class.csv exact 000-999 unique keys and counts.
    per_class_rows = list(rows(output / "per_class.csv"))
    require(
        [c["DDC"] for c in per_class_rows] == [f"{i:03d}" for i in range(1000)],
        "per_class.csv must have unique ordered keys 000-999",
    )
    test_count_by_code: dict[str, int] = {}
    for c in per_class_rows:
        code = c["DDC"]
        tc = int(c["test"])
        test_count_by_code[code] = tc
        require(
            int(c["train"]) == class_counts[code, "train"]
            and int(c["val"]) == class_counts[code, "val"]
            and tc == class_counts[code, "test"]
            and int(c["test_ood"]) == ood_by_code[code]
            and int(c["test_in_source"]) == in_by_code[code]
            and c["tail_bucket"] == tail_bucket(tc),
            f"Per-class count or bucket mismatch for {code}",
        )

    # Verify family_audit.csv integrity.
    audit_fids = set()
    for row in rows(output / "family_audit.csv"):
        fid = row["family_id"]
        require(
            fid not in audit_fids
            and fid.startswith("F")
            and int(row["member_count"]) >= 1
            and bool(row["reasons"].strip()),
            f"Malformed family_audit row: {row}",
        )
        audit_fids.add(fid)

    # Verify gold_audit_candidates.csv semantic fields & exact N/n sampling weights.
    gold_rows = list(rows(output / "gold_audit_candidates.csv"))
    require(len(gold_rows) == GOLD_AUDIT_SIZE, "Unexpected gold audit candidate count")
    test_stratum_pop: Counter = Counter()
    for wid, a in assignments_by_wid.items():
        if a["split"] == "test":
            test_stratum_pop[(tail_bucket(test_count_by_code[a["DDC"]]), a["ood_source"])] += 1
    gold_stratum_n = Counter((g["tail_bucket"], g["ood_source"]) for g in gold_rows)
    gold_ids = set()
    for g in gold_rows:
        wid = g["work_id"]
        require(wid not in gold_ids and split_of.get(wid) == "test", f"Invalid gold candidate {wid}")
        gold_ids.add(wid)
        src = selected[wid]
        asn = assignments_by_wid[wid]
        stratum = (g["tail_bucket"], g["ood_source"])
        expected_weight = f"{test_stratum_pop[stratum] / gold_stratum_n[stratum]:.4f}"
        require(
            g["family_id"] == asn["family_id"]
            and g["source_id"] == src["source_id"]
            and g["upstream_DDC"] == src["DDC"]
            and g["tail_bucket"] == tail_bucket(test_count_by_code[src["DDC"]])
            and g["ood_source"] == asn["ood_source"]
            and g["sampling_weight"] == expected_weight
            and g["Title"] == src["Title"]
            and g["abstract"] == src["abstract"]
            and g["verified_DDC"] == ""
            and g["catalogue_id"] == ""
            and g["evidence_url"] == ""
            and g["adjudicator_notes"] == "",
            f"Gold audit candidate semantic mismatch for {wid}",
        )

    # Independent P0 Gate 1: Cross-partition series-suffix & principal-title leakage check.
    corpus_boilerplate = find_boilerplate_sentences(corpus_other_abstracts)
    stripped_abs = strip_boilerplate_sentences(
        [e[3] for e in all_entries], boilerplate=corpus_boilerplate
    )
    word_lists = [a.split() for a in stripped_abs]
    norm_titles = [norm(e[2]) for e in all_entries]
    base_titles = [norm(strip_series_suffix(e[2])) for e in all_entries]
    principal_titles = [principal_title_key(e[2]) for e in all_entries]

    by_principal: dict[str, list[int]] = defaultdict(list)
    for i, pt in enumerate(principal_titles):
        if pt and len(pt.split()) >= 2 and len(pt) >= 8:
            by_principal[pt].append(i)
    for pt, idxs in by_principal.items():
        if len(idxs) < 2:
            continue
        word_cnt, char_cnt = len(pt.split()), len(pt)
        bare_idxs = [
            i
            for i in idxs
            if LEADING_ARTICLE.sub("", norm_titles[i]) == pt
            or LEADING_ARTICLE.sub("", base_titles[i]) == pt
        ]
        if bare_idxs and len(idxs) <= 200:
            for i in bare_idxs:
                for j in idxs:
                    if i == j or all_entries[i][0] == all_entries[j][0]:
                        continue
                    same_ddc = all_entries[i][1] == all_entries[j][1]
                    has_overlap = abstract_overlap_signal(word_lists[i], word_lists[j])
                    require(
                        not (
                            has_overlap
                            or (word_cnt >= 3 and char_cnt >= 14)
                            or (word_cnt == 2 and char_cnt >= 16)
                        ),
                        f"Cross-partition principal-title leak: {all_entries[i][2]!r} ({all_entries[i][0]}) "
                        f"vs {all_entries[j][2]!r} ({all_entries[j][0]})",
                    )
        if len(idxs) <= MAX_SERIES_BUCKET:
            for pos, i in enumerate(idxs):
                for j in idxs[:pos]:
                    if all_entries[i][0] == all_entries[j][0]:
                        continue
                    strong_overlap = abstract_overlap_signal(
                        word_lists[i], word_lists[j], min_jaccard=0.35, min_contiguous=15
                    )
                    require(
                        not strong_overlap,
                        f"Cross-partition subtitle-overlap leak: {all_entries[i][2]!r} ({all_entries[i][0]}) "
                        f"vs {all_entries[j][2]!r} ({all_entries[j][0]})",
                    )

    # Independent P0 Gate 2: Multi-tier near-duplicate check (4-gram >=60%, 3-gram >=50%, 8-gram >=15).
    if near:
        near_matches = run_near_pairs(stripped_abs, NEAR_TIERS)
        for tier_name, pairs in near_matches.items():
            for a, b in pairs:
                if all_entries[a][0] == all_entries[b][0]:
                    continue
                if tier_name == "near_3gram_50" and all_entries[a][1] != all_entries[b][1]:
                    if not _title_tokens_close(norm_titles[a], norm_titles[b]):
                        continue
                require(
                    False,
                    f"Cross-partition {tier_name} near-duplicate leak: "
                    f"{all_entries[a][2]!r} ({all_entries[a][0]}) vs "
                    f"{all_entries[b][2]!r} ({all_entries[b][0]})",
                )

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=FROZEN)
    parser.add_argument("--corpus", type=Path, default=RELEASE)
    parser.add_argument(
        "--skip-near",
        action="store_true",
        help="Skip C++17 multi-tier near-duplicate audit",
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="Skip manifest.sha256 pin check (for initial build before freezing pin)",
    )
    args = parser.parse_args()
    verify(
        args.release,
        args.corpus,
        near=not args.skip_near,
        check_manifest_pin=not args.no_pin,
    )
    print(
        f"Verified {TARGET_TRAIN:,} training works, {TARGET_VAL:,} validation works, "
        f"{TARGET_TEST:,} common test works, 26 reserved catalogue works, and {GOLD_AUDIT_SIZE} gold-audit candidates."
    )
