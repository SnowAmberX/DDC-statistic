"""Build the frozen, work-level DDC 40k training and 10k common test split."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from ag_review import review, shortlist
from subtitles import subtitle_quarantine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = ROOT / "data/cleaned_v3_1"
FROZEN = ROOT / "data/paper_40k_10k_v1"
VERSION = "ddc-paper-40k-10k-v1"
SOURCE_COMMIT = "6cef354177e824f541bff2437f3119cd5bc07387"
SOURCE_MANIFEST = "64cfe9ec819da8f0f4cf972b3805d6368bd5bf3e813837776046102619ed0911"
PLAN_HASH = "3c0f36c19e655d7ae8ee8ebc51a34cfcf107e467a5bd9c5b069f7b7d5df23006"
WORK_FIELDS = ["work_id", "source_id", "DDC", "Title", "abstract", "source"]
STAGES = ("original_train", "folded_validation", "additional_other", "reviewed_ag500")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write_table(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def digest(path, decoded=False):
    opener = gzip.open if decoded and path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rank(*parts):
    return hashlib.sha256("\0".join((VERSION, *parts)).encode()).digest()


def checked_inputs(corpus):
    require(
        digest(corpus / "manifest.json") == SOURCE_MANIFEST,
        "Wrong clean release manifest",
    )
    require(
        digest(HERE / "approved_quotas.csv") == PLAN_HASH,
        "Approved quota table changed",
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
    works = defaultdict(list)
    pool = []
    title_rows = []
    work_ids, source_ids = set(), set()
    for row in rows(corpus / "works.csv.gz"):
        wid, sid = row["work_id"], row["source_id"]
        require(
            wid not in work_ids and sid not in source_ids,
            "Repeated work or representative",
        )
        title_rows.append({"work_id": wid, "Title": row["Title"]})
        work_ids.add(wid)
        source_ids.add(sid)
        if row["source"] == "other":
            works[row["DDC"]].append(row)
        elif row["source"] == "AG News" and row["DDC"] == "500":
            pool.append(row)
        else:
            require(row["source"] == "AG News", "Unknown source")
    require(
        len(work_ids) == 197747
        and len(pool) == 9322
        and sum(map(len, works.values())) == 110762,
        "Unexpected source population",
    )
    wanted = {r["source_id"] for r in shortlist(pool)}
    provenance = {
        r["source_id"]: r
        for r in rows(corpus / "news_label_provenance.csv.gz")
        if r["source_id"] in wanted
    }
    audit = review(pool, list(rows(HERE / "ag500_decisions.csv")), provenance)
    quarantine = subtitle_quarantine(title_rows, rows(corpus / "catalogue_verified.csv"))
    require(
        all(r["work_id"] not in quarantine for r in audit if r["decision"] == "include"),
        "An admitted news work requires subtitle review",
    )
    return plan, works, audit, quarantine


def class_order(codes):
    return sorted(
        codes,
        key=lambda c: (hashlib.sha256(("ddc-train-40k-v1:" + c).encode()).digest(), c),
    )


def train_quotas(plan, capacities, admitted):
    # Reproduce the signed-off 0..28 interpolation using the original tie break.
    targets = {r["DDC文本"]: int(r["扩充前训练合计"]) for r in plan}
    require(sum(targets.values()) == 38351 and 0 <= admitted <= 28, "Invalid baseline")
    targets["500"] += admitted
    bounds = dict(capacities)
    bounds["500"] += admitted
    require(
        all(targets[c] <= bounds[c] for c in targets), "Insufficient baseline capacity"
    )
    require(sum(bounds.values()) >= 40000, "Insufficient total training capacity")
    order = class_order(targets)
    remaining = 40000 - sum(targets.values())
    for level in range(1, max(bounds.values()) + 1):
        for code in order:
            if targets[code] < level and targets[code] < bounds[code]:
                targets[code] += 1
                remaining -= 1
                if not remaining:
                    return targets
    raise ValueError("Unable to place training quotas")


def length_bands(pool):
    lengths = sorted(len(row["abstract"].split()) for row in pool)
    if not lengths:
        return []
    return [lengths[(len(lengths) - 1) * i // 4] for i in (1, 2, 3)]


def draw(pool, count, code, stage, cuts):
    """Systematically sample proportional to source-file and length-band size."""
    require(0 <= count <= len(pool), f"Not enough candidates for {code}/{stage}")
    if count == 0:
        return [], pool

    def key(row):
        source_file = row["source_id"].rsplit("#", 2)[0]
        band = bisect_right(cuts, len(row["abstract"].split()))
        return source_file, band, rank(stage, row["work_id"]), row["work_id"]

    ordered = sorted(pool, key=key)
    size = len(ordered)
    phase = int.from_bytes(rank("offset", code, stage), "big") % size
    indices = {(j * size + phase) // count for j in range(count)}
    return (
        [r for i, r in enumerate(ordered) if i in indices],
        [r for i, r in enumerate(ordered) if i not in indices],
    )


def fit_training_places(places, capacities):
    """Keep feasible class/stage quotas and move only unfillable training places."""
    ordered = class_order(places)
    deficits = Counter()
    totals = {}
    for code in ordered:
        available = capacities[code] - places[code]["reviewed_ag500"]
        require(available >= 0, f"Insufficient common test capacity for {code}")
        for stage in STAGES[:-1]:
            requested = places[code][stage]
            kept = min(requested, available)
            places[code][stage] = kept
            available -= kept
            deficits[stage] += requested - kept
        totals[code] = sum(places[code].values())
    for stage, count in deficits.items():
        for _ in range(count):
            available = (c for c in ordered if totals[c] < capacities[c])
            code = min(available, key=totals.get, default=None)
            require(code is not None, "Insufficient training capacity after quarantine")
            places[code][stage] += 1
            totals[code] += 1


def assemble(plan, groups, audit, quarantine):
    news = [{k: r[k] for k in WORK_FIELDS} for r in audit if r["decision"] == "include"]
    test_counts = {r["DDC文本"]: int(r["共同测试配额"]) for r in plan}
    capacity = {c: len(groups[c]) - n for c, n in test_counts.items()}
    for admitted, column in (
        (0, "最终训练_0条AG通过时"),
        (28, "最终训练_28条AG通过时"),
    ):
        endpoint = train_quotas(plan, capacity, admitted)
        require(
            all(endpoint[r["DDC文本"]] == int(r[column]) for r in plan),
            "Quota endpoints differ",
        )
    targets = train_quotas(plan, capacity, len(news))
    places = {}
    eligible = {}
    capacities = {}
    for p in plan:
        code = p["DDC文本"]
        core, folded = int(p["原训练配额"]), int(p["并入训练的原验证配额"])
        require(
            core + folded == int(p["扩充前训练合计"]) and not int(p["独立验证配额"]),
            f"Inconsistent approved baseline for {code}",
        )
        ag = len(news) if code == "500" else 0
        places[code] = {
            "original_train": core,
            "folded_validation": folded,
            "additional_other": targets[code] - core - folded - ag,
            "reviewed_ag500": ag,
        }
        eligible[code] = [r for r in groups[code] if r["work_id"] not in quarantine]
        capacities[code] = len(eligible[code]) - test_counts[code] + ag
    fit_training_places(places, capacities)

    sets = {"train": [], "test": []}
    assignments, classes = [], []
    for p in plan:
        code = p["DDC文本"]
        pool = eligible[code]
        cuts = length_bands(pool)
        counts = {"common_test": test_counts[code], **places[code]}
        for stage, quota in counts.items():
            split = "test" if stage == "common_test" else "train"
            if stage == "reviewed_ag500":
                selected = news if quota else []
            else:
                selected, pool = draw(pool, quota, code, stage, cuts)
            sets[split].extend(selected)
            assignments.extend(
                {
                    "work_id": row["work_id"],
                    "DDC": code,
                    "split": split,
                    "selection_stage": stage,
                }
                for row in selected
            )
        classes.append(
            {
                "DDC": code,
                "label": p["类名"],
                **counts,
                "train": sum(places[code].values()),
                "unused_other": len(pool),
                "quarantined_other": len(groups[code]) - len(eligible[code]),
            }
        )
    return sets, assignments, classes


def write_release(output, corpus, sets, assignments, classes, audit, quarantine):
    counts = Counter(r["selection_stage"] for r in assignments)
    require(
        counts["original_train"] == 35351
        and counts["folded_validation"] == 3000
        and counts["additional_other"] + counts["reviewed_ag500"] == 1649,
        "Stage totals differ",
    )
    ids = {r["work_id"] for r in assignments}
    require(
        len(ids) == len(assignments) == 50000
        and len(sets["train"]) == 40000
        and len(sets["test"]) == 10000,
        "Repeated or missing selected work",
    )
    for split, records in sets.items():
        ordered = sorted(
            records, key=lambda r: (rank("export", split, r["work_id"]), r["work_id"])
        )
        write_table(output / f"{split}.csv", WORK_FIELDS, ordered)
    write_table(
        output / "assignments.csv",
        assignments[0].keys(),
        sorted(assignments, key=lambda r: r["work_id"]),
    )
    write_table(output / "per_class.csv", classes[0].keys(), classes)
    write_table(output / "ag500_review.csv", audit[0].keys(), audit)
    write_table(
        output / "subtitle_quarantine.csv",
        ["work_id", "normalized_main_title"],
        ({"work_id": wid, "normalized_main_title": quarantine[wid]} for wid in sorted(quarantine)),
    )
    manifest = {
        "subtitle_quarantine_works": len(quarantine),
        "version": VERSION,
        "clean_commit": SOURCE_COMMIT,
        "clean_manifest_sha256": SOURCE_MANIFEST,
        "independent_validation": 0,
        "reserved_catalogue_works": 26,
        "catalogue_sha256": digest(corpus / "catalogue_verified.csv"),
        "selection_stages": dict(counts),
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
            n: digest(HERE / n)
            for n in (
                "build.py",
                "ag_review.py",
                "subtitles.py",
                "ag500_decisions.csv",
                "approved_quotas.csv",
            )
        },
        "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir())},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build(corpus, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    plan, groups, audit, quarantine = checked_inputs(corpus)
    sets, assignments, classes = assemble(plan, groups, audit, quarantine)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ddc-paper-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        manifest = write_release(stage, corpus, sets, assignments, classes, audit, quarantine)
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
