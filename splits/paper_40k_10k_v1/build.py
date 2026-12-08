"""Build the frozen, family-level DDC paper split (40k train / 3k val / 10k test).

Key design guarantees:
  - Leakage prevention: Balanced parenthetical series/edition/volume suffix + colon/dash
    principal-title isolation (with leading-article normalization), plus boilerplate-stripped
    3-tier near-duplicate clustering (4-gram >=60%, 3-gram >=50%, 8-gram >=15) into atomic
    leak-proof families.
  - Splitting & OOD: Fixed 3,000-work independent validation set, length-band stratification
    without forced source-file equal-ratio pairing, and bidirectional full-lineage Cross-Source
    OOD holdout across group_members.csv.gz.
  - Text preprocessing: Deterministic repair of glued sentence punctuation (protecting URLs,
    domains, code identifiers, abbreviations, and TitleCase brands), pure author-bio
    filtering, and clean-priority admission for val/test (rare fallbacks marked
    quality_exception=1).
  - Long-tail & Gold audit: Tail test floor lifted toward 6 where capacity permits, explicit
    Head/Mid/Tail buckets, and a 400-work stratified gold-audit queue with sampling_weight
    alongside the 26 catalogue-verified books.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from ag_review import review, shortlist
from families import build_families
from preprocess import inspect_quality, repair_glued_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "data/cleaned_v3_1"
FROZEN = ROOT / "data/paper_40k_10k_v1"

VERSION = "ddc-paper-40k-10k-v1"
SOURCE_COMMIT = "6cef354177e824f541bff2437f3119cd5bc07387"
SOURCE_MANIFEST = "64cfe9ec819da8f0f4cf972b3805d6368bd5bf3e813837776046102619ed0911"
PLAN_HASH = "3c0f36c19e655d7ae8ee8ebc51a34cfcf107e467a5bd9c5b069f7b7d5df23006"
AG_DECISIONS_HASH = "06fb1796e997ec77a4ec4376ebae15e75d7ab8cc1348a553fe281cde8c1f0cd2"

WORK_FIELDS = ["work_id", "source_id", "DDC", "Title", "abstract", "source"]
TARGET_TEST = 10000
TARGET_VAL = 3000
TARGET_TRAIN = 40000
GOLD_AUDIT_SIZE = 400

# Source files held out globally from train/val across full upstream member lineage.
GLOBAL_OOD_FILES = frozenset({"data/data_merge/book_descriptions_all2.csv"})


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_table(path: Path, fields: list[str] | tuple[str, ...], records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def digest(path: Path, decoded: bool = False) -> str:
    opener = gzip.open if decoded and path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(*parts: str) -> bytes:
    return hashlib.sha256("\0".join((VERSION, *parts)).encode("utf-8")).digest()


def source_file_of(row: dict) -> str:
    return row["source_id"].rsplit("#", 2)[0]


def source_file_from_sid(source_id: str) -> str:
    return source_id.rsplit("#", 2)[0]


def tail_bucket(test_count: int) -> str:
    if test_count == 0:
        return "none"
    if test_count <= 3:
        return "tail_1_3"
    if test_count <= 9:
        return "mid_4_9"
    return "head_10_plus"


def checked_inputs(corpus: Path):
    require(
        digest(corpus / "manifest.json") == SOURCE_MANIFEST,
        "Wrong clean release manifest",
    )
    require(
        digest(HERE / "approved_quotas.csv") == PLAN_HASH,
        "Approved quota table changed",
    )
    require(
        digest(HERE / "ag500_decisions.csv") == AG_DECISIONS_HASH,
        "AG500 decisions table changed",
    )
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    for name in (
        "works.csv.gz",
        "news_label_provenance.csv.gz",
        "catalogue_verified.csv",
        "group_members.csv.gz",
        "review_source_links.csv.gz",
    ):
        require(
            digest(corpus / name, decoded=True)
            == manifest["output_content_sha256"][name],
            f"Input content hash differs for {name}",
        )
    plan = list(rows(HERE / "approved_quotas.csv"))
    codes = [r["DDC文本"] for r in plan]
    require(codes == [f"{i:03}" for i in range(1000)], "Incomplete quota table")

    other_works = []
    ag500_pool = []
    work_ids, source_ids = set(), set()
    for row in rows(corpus / "works.csv.gz"):
        wid, sid = row["work_id"], row["source_id"]
        require(
            wid not in work_ids and sid not in source_ids,
            "Repeated work or representative",
        )
        work_ids.add(wid)
        source_ids.add(sid)
        if row["source"] == "other":
            other_works.append(row)
        elif row["source"] == "AG News" and row["DDC"] == "500":
            ag500_pool.append(row)
        else:
            require(row["source"] == "AG News", "Unknown source")

    require(
        len(work_ids) == 197747
        and len(ag500_pool) == 9322
        and len(other_works) == 110762,
        "Unexpected source population",
    )

    # Load full upstream eligible member source files per work_id for strict lineage OOD.
    work_all_sources: dict[str, set[str]] = defaultdict(set)
    for row in rows(corpus / "group_members.csv.gz"):
        if row["decision"] == "eligible" and row["work_id"] in work_ids:
            work_all_sources[row["work_id"]].add(source_file_from_sid(row["source_id"]))

    wanted = {r["source_id"] for r in shortlist(ag500_pool)}
    provenance = {
        r["source_id"]: r
        for r in rows(corpus / "news_label_provenance.csv.gz")
        if r["source_id"] in wanted
    }
    audit = review(ag500_pool, list(rows(HERE / "ag500_decisions.csv")), provenance)
    catalogue = list(rows(corpus / "catalogue_verified.csv"))
    require(len(catalogue) == 26, "Expected 26 catalogue-verified works")
    return plan, other_works, audit, catalogue, work_all_sources


def preprocess_works(
    works: list[dict], work_all_sources: dict[str, set[str]]
) -> tuple[list[dict], dict[str, dict]]:
    """Repair glued sentence punctuation and compute quality + lineage metadata."""
    processed = []
    meta: dict[str, dict] = {}
    for row in works:
        repaired_title, t_fixes = repair_glued_text(row["Title"])
        repaired_abs, a_fixes = repair_glued_text(row["abstract"])
        flags = inspect_quality(repaired_title, repaired_abs)
        sf = source_file_of(row)
        all_sfs = frozenset(work_all_sources.get(row["work_id"], {sf}) | {sf})
        clean_row = {
            "work_id": row["work_id"],
            "source_id": row["source_id"],
            "DDC": row["DDC"],
            "Title": repaired_title,
            "abstract": repaired_abs,
            "source": row["source"],
        }
        processed.append(clean_row)
        meta[row["work_id"]] = {
            "text_repaired": int((t_fixes + a_fixes) > 0),
            "repair_count": t_fixes + a_fixes,
            "quality_flags": flags,
            "source_file": sf,
            "all_source_files": all_sfs,
        }
    return processed, meta


def length_bands(items: list[dict]) -> list[int]:
    lengths = sorted(len(row["abstract"].split()) for row in items)
    if not lengths:
        return []
    return [lengths[(len(lengths) - 1) * i // 4] for i in (1, 2, 3)]


def draw_families(
    family_reps: list[dict],
    count: int,
    code: str,
    stage: str,
    cuts: list[int],
    meta: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """Systematically sample families stratified by abstract length band (not source_file)."""
    require(0 <= count <= len(family_reps), f"Not enough families for {code}/{stage}")
    if count == 0:
        return [], family_reps

    def key(row: dict):
        band = bisect_right(cuts, len(row["abstract"].split()))
        fid = meta[row["work_id"]]["family_id"]
        return band, rank(stage, fid), fid

    ordered = sorted(family_reps, key=key)
    size = len(ordered)
    phase = int.from_bytes(rank("offset", code, stage), "big") % size
    indices = {(j * size + phase) // count for j in range(count)}
    picked = [r for i, r in enumerate(ordered) if i in indices]
    left = [r for i, r in enumerate(ordered) if i not in indices]
    return picked, left


def select_ood_sources(
    by_code_families: dict[str, dict[str, list[dict]]],
    base_test: dict[str, int],
    meta: dict[str, dict],
) -> dict[str, set[str]]:
    """Deterministically select per-class Cross-Source OOD files across full upstream lineage."""
    ood_for_code: dict[str, set[str]] = {}
    for code, fam_map in sorted(by_code_families.items()):
        # Map each source file to all families whose upstream eligible members touch it.
        sf_to_fams: dict[str, set[str]] = defaultdict(set)
        rep_sfs_by_sf: dict[str, set[str]] = defaultdict(set)
        for fid, members in fam_map.items():
            for m in members:
                wmeta = meta[m["work_id"]]
                rep_sfs_by_sf[wmeta["source_file"]].add(fid)
                for sf in wmeta["all_source_files"]:
                    sf_to_fams[sf].add(fid)

        total_fams = len(fam_map)
        chosen: set[str] = set()
        # Always hold out any global OOD files touched by any member in this class.
        for gsf in sorted(GLOBAL_OOD_FILES):
            if gsf in sf_to_fams:
                chosen.add(gsf)

        # If no global OOD file in this class and class has test>=2 & >=2 rep source files,
        # pick 1 per-class OOD file whose full-lineage holdout still leaves ample non-OOD families.
        if not chosen and base_test.get(code, 0) >= 2 and len(rep_sfs_by_sf) >= 2:
            candidates = []
            for sf in sorted(rep_sfs_by_sf):
                touched = sf_to_fams[sf]
                remaining = total_fams - len(touched)
                if len(rep_sfs_by_sf[sf]) >= 1 and remaining >= max(
                    10, math.ceil(0.60 * total_fams)
                ):
                    candidates.append(sf)
            if candidates:
                candidates.sort(key=lambda sf: (rank("ood_source", code, sf), sf))
                chosen.add(candidates[0])
        ood_for_code[code] = chosen
    return ood_for_code


def compute_test_quotas(
    plan: list[dict],
    total_fams_by_code: dict[str, int],
    non_ood_fams_by_code: dict[str, int],
) -> dict[str, int]:
    """Rebalance test quotas to lift tail floor toward 6 where capacity permits, summing to 10,000."""
    quotas = {}
    for p in plan:
        code = p["DDC文本"]
        q = int(p["共同测试配额"])
        max_test = (
            max(0, total_fams_by_code[code] - 1) if non_ood_fams_by_code[code] >= 1 else 0
        )
        quotas[code] = min(q, max_test)

    lift_order = sorted(
        [
            c
            for c, q in quotas.items()
            if 1 <= q < 6 and total_fams_by_code[c] >= 20 and non_ood_fams_by_code[c] >= 14
        ],
        key=lambda c: (quotas[c], rank("lift_test", c), c),
    )
    for code in lift_order:
        cap = min(6, total_fams_by_code[code] - 14)
        if cap > quotas[code]:
            quotas[code] = cap

    diff = sum(quotas.values()) - TARGET_TEST
    if diff > 0:
        while diff > 0:
            max_q = max(quotas.values())
            donors = sorted(
                [c for c, q in quotas.items() if q == max_q],
                key=lambda c: (rank("trim_test", str(max_q), c), c),
            )
            for c in donors:
                if diff == 0:
                    break
                quotas[c] -= 1
                diff -= 1
    elif diff < 0:
        need = -diff
        while need > 0:
            receivers = sorted(
                [
                    c
                    for c, q in quotas.items()
                    if q >= 1 and total_fams_by_code[c] - q >= 15 and q < 16
                ],
                key=lambda c: (quotas[c], rank("topup_test", c), c),
            )
            require(bool(receivers), "Unable to reach target test size")
            for c in receivers:
                if need == 0:
                    break
                quotas[c] += 1
                need -= 1
    require(sum(quotas.values()) == TARGET_TEST, "Test quotas do not sum to 10,000")
    return quotas


def compute_val_quotas(
    plan: list[dict],
    remaining_non_ood_fams: dict[str, int],
) -> dict[str, int]:
    """Allocate exactly 3,000 independent validation works from non-OOD remaining families."""
    quotas = {}
    for p in plan:
        code = p["DDC文本"]
        base_v = int(p["并入训练的原验证配额"])
        max_v = max(0, remaining_non_ood_fams[code] - 1)
        quotas[code] = min(base_v, max_v)

    diff = TARGET_VAL - sum(quotas.values())
    if diff > 0:
        while diff > 0:
            receivers = sorted(
                [
                    c
                    for c, v in quotas.items()
                    if remaining_non_ood_fams[c] - v >= 15 and v < 8
                ],
                key=lambda c: (quotas[c], rank("topup_val", c), c),
            )
            require(bool(receivers), "Unable to reach target validation size")
            for c in receivers:
                if diff == 0:
                    break
                quotas[c] += 1
                diff -= 1
    elif diff < 0:
        excess = -diff
        while excess > 0:
            max_v = max(quotas.values())
            donors = sorted(
                [c for c, v in quotas.items() if v == max_v],
                key=lambda c: (rank("trim_val", str(max_v), c), c),
            )
            for c in donors:
                if excess == 0:
                    break
                quotas[c] -= 1
                excess -= 1
    require(sum(quotas.values()) == TARGET_VAL, "Validation quotas do not sum to 3,000")
    return quotas


def compute_train_quotas(
    codes: list[str],
    train_capacity: dict[str, int],
    ag500_count: int,
) -> dict[str, int]:
    """Water-fill training quotas across all populated classes to hit exactly 40,000."""
    targets = {c: 0 for c in codes}
    bounds = dict(train_capacity)
    targets["500"] = ag500_count
    bounds["500"] += ag500_count
    require(sum(bounds.values()) >= TARGET_TRAIN, "Insufficient total training capacity")

    order = sorted(
        codes,
        key=lambda c: (hashlib.sha256(("ddc-train-40k-v1:" + c).encode()).digest(), c),
    )
    remaining = TARGET_TRAIN - ag500_count
    max_bound = max(bounds.values())
    for level in range(1, max_bound + 1):
        for code in order:
            if targets[code] < level and targets[code] < bounds[code]:
                targets[code] += 1
                remaining -= 1
                if remaining == 0:
                    return targets
    raise ValueError("Unable to place 40,000 training quotas")


def pick_family_rep(members: list[dict], meta: dict[str, dict]) -> dict:
    """Choose one deterministic representative per family (preferring clean quality)."""
    return min(
        members,
        key=lambda r: (
            "author_bio" in meta[r["work_id"]]["quality_flags"],
            len(meta[r["work_id"]]["quality_flags"]),
            rank("rep", r["work_id"]),
            r["work_id"],
        ),
    )


def select_gold_audit_candidates(
    test_rows: list[dict],
    assignment_by_wid: dict[str, dict],
    per_class_test: dict[str, int],
) -> list[dict]:
    """Deterministically sample 400 test works with tail/mid oversampling + sampling_weight."""
    strata: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in test_rows:
        wid = row["work_id"]
        b = tail_bucket(per_class_test[row["DDC"]])
        ood = int(assignment_by_wid[wid]["ood_source"])
        strata[(b, ood)].append(row)

    # Minimum floors for tail & mid strata so rare/OOD slices have statistical power.
    floors = {
        ("tail_1_3", 1): 12,
        ("tail_1_3", 0): 28,
        ("mid_4_9", 1): 18,
        ("mid_4_9", 0): 42,
    }
    alloc: dict[tuple[str, int], int] = {}
    for k, items in sorted(strata.items()):
        alloc[k] = min(len(items), floors.get(k, 0))

    # Distribute remaining budget proportionally across head strata (and any uncapped strata).
    rem_budget = GOLD_AUDIT_SIZE - sum(alloc.values())
    require(rem_budget >= 0, "Gold audit floors exceed total size")
    head_keys = [k for k in sorted(strata) if k[0] == "head_10_plus"]
    head_total = sum(len(strata[k]) - alloc[k] for k in head_keys)
    remainders = []
    for k in head_keys:
        avail = len(strata[k]) - alloc[k]
        exact = rem_budget * avail / head_total if head_total else 0.0
        add = min(avail, int(math.floor(exact)))
        alloc[k] += add
        remainders.append((exact - add, k))

    need = GOLD_AUDIT_SIZE - sum(alloc.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, k in remainders:
        if need == 0:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            need -= 1
    require(sum(alloc.values()) == GOLD_AUDIT_SIZE, "Gold audit allocation mismatch")

    selected = []
    for k, items in sorted(strata.items()):
        take = alloc[k]
        if take == 0:
            continue
        weight = f"{len(items) / take:.4f}"
        ordered = sorted(items, key=lambda r: (rank("gold_audit", r["work_id"]), r["work_id"]))
        for r in ordered[:take]:
            wid = r["work_id"]
            selected.append(
                {
                    "work_id": wid,
                    "family_id": assignment_by_wid[wid]["family_id"],
                    "source_id": r["source_id"],
                    "upstream_DDC": r["DDC"],
                    "tail_bucket": k[0],
                    "ood_source": k[1],
                    "sampling_weight": weight,
                    "Title": r["Title"],
                    "abstract": r["abstract"],
                    "verified_DDC": "",
                    "catalogue_id": "",
                    "evidence_url": "",
                    "adjudicator_notes": "",
                }
            )
    selected.sort(key=lambda r: (r["upstream_DDC"], r["work_id"]))
    require(len(selected) == GOLD_AUDIT_SIZE, "Unexpected gold audit candidate count")
    return selected


def assemble(plan, other_works, audit, catalogue, work_all_sources):
    admitted_news = [
        {k: r[k] for k in WORK_FIELDS} for r in audit if r["decision"] == "include"
    ]
    all_raw = other_works + admitted_news
    processed, meta = preprocess_works(all_raw, work_all_sources)

    family_of, catalogue_linked, family_audit = build_families(processed, catalogue)
    for wid, fid in family_of.items():
        meta[wid]["family_id"] = fid

    news_rows = [
        r for r in processed if r["source"] == "AG News" and r["work_id"] not in catalogue_linked
    ]
    other_rows = [r for r in processed if r["source"] == "other"]

    # Exclude catalogue-linked works and cross-DDC families to prevent cross-partition leakage.
    fams_ddcs: dict[str, set[str]] = defaultdict(set)
    for r in other_rows:
        if r["work_id"] not in catalogue_linked:
            fams_ddcs[family_of[r["work_id"]]].add(r["DDC"])
    cross_ddc_families = {fid for fid, ddcs in fams_ddcs.items() if len(ddcs) > 1}

    raw_by_code: dict[str, list[dict]] = defaultdict(list)
    for r in other_rows:
        wid = r["work_id"]
        fid = family_of[wid]
        if wid in catalogue_linked or fid in cross_ddc_families:
            continue
        raw_by_code[r["DDC"]].append(r)

    by_code_families: dict[str, dict[str, list[dict]]] = {}
    excluded_author_bio = 0
    for p in plan:
        code = p["DDC文本"]
        items = raw_by_code.get(code, [])
        non_bio = [
            r for r in items if "author_bio" not in meta[r["work_id"]]["quality_flags"]
        ]
        if non_bio:
            excluded_author_bio += len(items) - len(non_bio)
            usable = non_bio
        else:
            usable = items
        fmap: dict[str, list[dict]] = defaultdict(list)
        for r in usable:
            fmap[family_of[r["work_id"]]].append(r)
        by_code_families[code] = fmap

    base_test = {p["DDC文本"]: int(p["共同测试配额"]) for p in plan}
    ood_sources = select_ood_sources(by_code_families, base_test, meta)

    # Full-lineage OOD split:
    # - A family is blocked from train/val if ANY member's upstream eligible source files touch ood_sfs.
    # - For test OOD, we only admit a family whose chosen representative has source_file in ood_sfs
    #   (families that touch ood_sfs only via non-representative lineage are withheld from both
    #   train/val and OOD test so lineage stays 100% clean).
    ood_fams_by_code: dict[str, list[dict]] = {}
    non_ood_fams_by_code: dict[str, list[dict]] = {}
    lineage_withheld_families = 0

    for p in plan:
        code = p["DDC文本"]
        fmap = by_code_families[code]
        ood_sfs = ood_sources[code]
        ood_reps, non_ood_reps = [], []
        for fid, members in sorted(fmap.items()):
            touches_ood_lineage = any(
                bool(meta[m["work_id"]]["all_source_files"] & ood_sfs) for m in members
            )
            if touches_ood_lineage:
                # Require ALL eligible upstream source files of an OOD test member to lie
                # inside ood_sfs so bidirectional lineage overlap with train/val is strictly 0.
                pure_ood_members = [
                    m
                    for m in members
                    if meta[m["work_id"]]["source_file"] in ood_sfs
                    and meta[m["work_id"]]["all_source_files"].issubset(ood_sfs)
                ]
                if pure_ood_members:
                    ood_reps.append(pick_family_rep(pure_ood_members, meta))
                else:
                    lineage_withheld_families += 1
            else:
                non_ood_reps.append(pick_family_rep(members, meta))
        ood_fams_by_code[code] = ood_reps
        non_ood_fams_by_code[code] = non_ood_reps

    total_fams_by_code = {
        c: len(ood_fams_by_code[c]) + len(non_ood_fams_by_code[c])
        for c in by_code_families
    }
    non_ood_count_by_code = {c: len(non_ood_fams_by_code[c]) for c in by_code_families}

    test_quotas = compute_test_quotas(plan, total_fams_by_code, non_ood_count_by_code)

    sets: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    assignments: list[dict] = []
    remaining_non_ood: dict[str, list[dict]] = {}
    test_ood_counts: Counter = Counter()
    test_in_counts: Counter = Counter()

    def split_clean_and_flagged(reps: list[dict]) -> tuple[list[dict], list[dict]]:
        clean = [r for r in reps if not meta[r["work_id"]]["quality_flags"]]
        flagged = [r for r in reps if meta[r["work_id"]]["quality_flags"]]
        return clean, flagged

    def draw_with_quality_priority(
        reps: list[dict], count: int, code: str, stage: str, cuts: list[int]
    ) -> tuple[list[dict], list[dict], set[str]]:
        if count == 0:
            return [], reps, set()
        clean, flagged = split_clean_and_flagged(reps)
        if len(clean) >= count:
            picked, left_clean = draw_families(clean, count, code, stage, cuts, meta)
            return picked, left_clean + flagged, set()
        need_flagged = count - len(clean)
        picked_flag, left_flag = draw_families(
            flagged, need_flagged, code, stage + "_fallback", cuts, meta
        )
        exceptions = {r["work_id"] for r in picked_flag}
        return clean + picked_flag, left_flag, exceptions

    for p in plan:
        code = p["DDC文本"]
        q = test_quotas[code]
        all_reps = ood_fams_by_code[code] + non_ood_fams_by_code[code]
        cuts = length_bands(all_reps)

        ood_reps = ood_fams_by_code[code]
        non_ood_reps = non_ood_fams_by_code[code]

        has_global_ood = bool(ood_sources[code] & GLOBAL_OOD_FILES)
        max_ood_take = q if has_global_ood else max(1, round(0.40 * q))
        ood_take = min(len(ood_reps), max_ood_take) if q > 0 and ood_reps else 0
        in_take = q - ood_take
        if in_take > len(non_ood_reps) - 1 and len(non_ood_reps) >= 1:
            short = in_take - (len(non_ood_reps) - 1)
            extra_ood = min(short, len(ood_reps) - ood_take)
            ood_take += extra_ood
            in_take -= extra_ood

        picked_ood, _, exc_ood = draw_with_quality_priority(
            ood_reps, ood_take, code, "test_ood", cuts
        )
        picked_in, left_non_ood, exc_in = draw_with_quality_priority(
            non_ood_reps, in_take, code, "test_in_source", cuts
        )
        remaining_non_ood[code] = left_non_ood
        test_ood_counts[code] = len(picked_ood)
        test_in_counts[code] = len(picked_in)

        for row in picked_ood:
            wid = row["work_id"]
            sets["test"].append(row)
            assignments.append(
                {
                    "work_id": wid,
                    "family_id": meta[wid]["family_id"],
                    "DDC": code,
                    "split": "test",
                    "selection_stage": "common_test_ood",
                    "ood_source": 1,
                    "text_repaired": meta[wid]["text_repaired"],
                    "quality_flags": "|".join(meta[wid]["quality_flags"]),
                    "quality_exception": int(wid in exc_ood),
                }
            )
        for row in picked_in:
            wid = row["work_id"]
            sets["test"].append(row)
            assignments.append(
                {
                    "work_id": wid,
                    "family_id": meta[wid]["family_id"],
                    "DDC": code,
                    "split": "test",
                    "selection_stage": "common_test_in_source",
                    "ood_source": 0,
                    "text_repaired": meta[wid]["text_repaired"],
                    "quality_flags": "|".join(meta[wid]["quality_flags"]),
                    "quality_exception": int(wid in exc_in),
                }
            )

    rem_counts = {c: len(reps) for c, reps in remaining_non_ood.items()}
    val_quotas = compute_val_quotas(plan, rem_counts)
    for p in plan:
        code = p["DDC文本"]
        vq = val_quotas[code]
        reps = remaining_non_ood[code]
        cuts = length_bands(reps)
        picked_val, left_for_train, exc_val = draw_with_quality_priority(
            reps, vq, code, "independent_val", cuts
        )
        remaining_non_ood[code] = left_for_train
        for row in picked_val:
            wid = row["work_id"]
            sets["val"].append(row)
            assignments.append(
                {
                    "work_id": wid,
                    "family_id": meta[wid]["family_id"],
                    "DDC": code,
                    "split": "val",
                    "selection_stage": "independent_val",
                    "ood_source": 0,
                    "text_repaired": meta[wid]["text_repaired"],
                    "quality_flags": "|".join(meta[wid]["quality_flags"]),
                    "quality_exception": int(wid in exc_val),
                }
            )

    train_cap = {c: len(reps) for c, reps in remaining_non_ood.items()}
    codes = [p["DDC文本"] for p in plan]
    train_quotas = compute_train_quotas(codes, train_cap, len(news_rows))

    classes = []
    for p in plan:
        code = p["DDC文本"]
        ag_n = len(news_rows) if code == "500" else 0
        other_tq = train_quotas[code] - ag_n
        reps = remaining_non_ood[code]
        cuts = length_bands(reps)
        picked_tr, unused_reps, exc_tr = draw_with_quality_priority(
            reps, other_tq, code, "train_other", cuts
        )
        for row in picked_tr:
            wid = row["work_id"]
            sets["train"].append(row)
            assignments.append(
                {
                    "work_id": wid,
                    "family_id": meta[wid]["family_id"],
                    "DDC": code,
                    "split": "train",
                    "selection_stage": "train_other",
                    "ood_source": 0,
                    "text_repaired": meta[wid]["text_repaired"],
                    "quality_flags": "|".join(meta[wid]["quality_flags"]),
                    "quality_exception": int(wid in exc_tr),
                }
            )
        if ag_n:
            for row in news_rows:
                wid = row["work_id"]
                sets["train"].append(row)
                assignments.append(
                    {
                        "work_id": wid,
                        "family_id": meta[wid]["family_id"],
                        "DDC": code,
                        "split": "train",
                        "selection_stage": "reviewed_ag500",
                        "ood_source": 0,
                        "text_repaired": meta[wid]["text_repaired"],
                        "quality_flags": "|".join(meta[wid]["quality_flags"]),
                        "quality_exception": 0,
                    }
                )
        classes.append(
            {
                "DDC": code,
                "label": p["类名"],
                "train": train_quotas[code],
                "val": val_quotas[code],
                "test": test_quotas[code],
                "test_ood": test_ood_counts[code],
                "test_in_source": test_in_counts[code],
                "reviewed_ag500": ag_n,
                "unused_other_families": len(unused_reps),
                "tail_bucket": tail_bucket(test_quotas[code]),
            }
        )

    assignment_by_wid = {a["work_id"]: a for a in assignments}
    gold_candidates = select_gold_audit_candidates(
        sets["test"], assignment_by_wid, test_quotas
    )
    stats = {
        "excluded_catalogue_linked_works": len(catalogue_linked),
        "excluded_cross_ddc_families": len(cross_ddc_families),
        "excluded_author_bio_works": excluded_author_bio,
        "ood_lineage_withheld_families": lineage_withheld_families,
        "multi_member_families": len(family_audit),
        "text_repaired_selected_works": sum(a["text_repaired"] for a in assignments),
        "ood_classes": sum(1 for c in classes if c["test_ood"] > 0),
        "ood_test_works": sum(c["test_ood"] for c in classes),
        "quality_exceptions_by_split": dict(
            Counter(a["split"] for a in assignments if a["quality_exception"])
        ),
    }
    return sets, assignments, classes, family_audit, gold_candidates, stats


def write_release(
    output: Path,
    corpus: Path,
    sets: dict[str, list[dict]],
    assignments: list[dict],
    classes: list[dict],
    family_audit: list[dict],
    gold_candidates: list[dict],
    audit: list[dict],
    stats: dict,
) -> dict:
    require(
        len(sets["train"]) == TARGET_TRAIN
        and len(sets["val"]) == TARGET_VAL
        and len(sets["test"]) == TARGET_TEST,
        "Split sizes disagree with targets",
    )
    ids = {r["work_id"] for r in assignments}
    require(
        len(ids) == len(assignments) == TARGET_TRAIN + TARGET_VAL + TARGET_TEST,
        "Repeated or missing selected work",
    )
    for split, records in sets.items():
        ordered = sorted(
            records, key=lambda r: (rank("export", split, r["work_id"]), r["work_id"])
        )
        write_table(output / f"{split}.csv", WORK_FIELDS, ordered)

    write_table(
        output / "assignments.csv",
        list(assignments[0].keys()),
        sorted(assignments, key=lambda r: r["work_id"]),
    )
    write_table(output / "per_class.csv", list(classes[0].keys()), classes)
    write_table(
        output / "family_audit.csv",
        [
            "family_id",
            "member_count",
            "catalogue_linked",
            "reasons",
            "ddcs",
            "work_ids",
            "sample_title",
        ],
        family_audit,
    )
    write_table(
        output / "gold_audit_candidates.csv",
        list(gold_candidates[0].keys()),
        gold_candidates,
    )
    write_table(output / "ag500_review.csv", list(audit[0].keys()), audit)

    stage_counts = dict(Counter(r["selection_stage"] for r in assignments))
    manifest = {
        "version": VERSION,
        "clean_commit": SOURCE_COMMIT,
        "clean_manifest_sha256": SOURCE_MANIFEST,
        "independent_validation": TARGET_VAL,
        "reserved_catalogue_works": 26,
        "gold_audit_candidates": GOLD_AUDIT_SIZE,
        "catalogue_sha256": digest(corpus / "catalogue_verified.csv"),
        "selection_stages": stage_counts,
        "preprocessing_and_isolation": stats,
        "ag500_pool": 9322,
        "ag500_review_outcomes": dict(Counter(r["decision"] for r in audit)),
        "splits": {
            k: {
                "works": len(v),
                "classes": len({r["DDC"] for r in v}),
                "sources": dict(Counter(r["source"] for r in v)),
            }
            for k, v in sets.items()
        },
        "build_inputs_sha256": {
            "build.py": digest(HERE / "build.py"),
            "families.py": digest(HERE / "families.py"),
            "preprocess.py": digest(HERE / "preprocess.py"),
            "near_match.cpp": digest(HERE / "near_match.cpp"),
            "approved_quotas.csv": digest(HERE / "approved_quotas.csv"),
            "ag500_decisions.csv": digest(HERE / "ag500_decisions.csv"),
            "ag_review.py": digest(HERE / "ag_review.py"),
        },
        "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir())},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build(corpus: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    plan, other_works, audit, catalogue, work_all_sources = checked_inputs(corpus)
    sets, assignments, classes, family_audit, gold_candidates, stats = assemble(
        plan, other_works, audit, catalogue, work_all_sources
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ddc-paper-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        manifest = write_release(
            stage,
            corpus,
            sets,
            assignments,
            classes,
            family_audit,
            gold_candidates,
            audit,
            stats,
        )
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=RELEASE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.corpus, args.output)["splits"], sort_keys=True))
