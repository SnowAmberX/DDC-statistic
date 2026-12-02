"""Check the cleaned corpus, its provenance and the pinned build inputs offline."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from records import reader


HERE = Path(__file__).resolve().parent
WORK_FIELDS = ["work_id", "source_id", "DDC", "Title", "abstract", "source"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hashes(folder, expected, decode=False):
    for name, hexdigest in expected.items():
        require(Path(name).name == name, f"Unexpected manifest path {name!r}")
        path = folder / name
        opener = gzip.open if decode and path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        require(actual == hexdigest, f"SHA-256 mismatch for {path}")


def verify(release):
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    outputs = manifest["output_content_sha256"]
    require(
        set(outputs) == {p.name for p in release.iterdir()} - {"manifest.json"},
        "Release file list differs from the manifest",
    )
    check_hashes(release, outputs, decode=True)
    check_hashes(HERE, manifest["code_sha256"])
    check_hashes(HERE / "reference", manifest["reference_sha256"])
    summary = json.loads((release / "summary.json").read_text(encoding="utf-8"))

    works = {}
    classes, sources = Counter(), Counter()
    with reader(release / "works.csv.gz") as rows:
        require(rows.fieldnames == WORK_FIELDS, "Unexpected ordinary corpus columns")
        for row in rows:
            wid, sid, ddc = row["work_id"], row["source_id"], row["DDC"]
            require(
                wid and sid and wid not in works, f"Invalid or repeated work {wid!r}"
            )
            require(
                row["Title"].strip() and row["abstract"].strip(),
                f"Missing text for {wid}",
            )
            require(row["source"] in {"AG News", "other"}, f"Unknown source for {wid}")
            works[wid] = (sid, ddc)
            classes[ddc] += 1
            sources[row["source"]] += 1
    require(
        len(works) == summary["works"] and sources == summary["works_by_source"],
        "Ordinary corpus totals differ from summary",
    )
    with (
        reader(release / "per_class.csv") as rows,
        reader(HERE / "reference/sections.csv") as ref,
    ):
        for i, (row, section) in enumerate(zip(rows, ref, strict=True)):
            code = row["DDC"]
            require(
                code == f"{i:03}" == section["DDC"]
                and row["label"] == section["label"],
                f"Unexpected class at row {i + 1}",
            )
            require(int(row["works"]) == classes[code], f"Incorrect count for {code}")
            require(
                not classes[code] or row["label"] != "[Unassigned]",
                f"Unassigned code {code}",
            )
        require(
            i == 999
            and set(classes) <= {f"{n:03}" for n in range(1000)}
            and len(classes) == summary["represented_classes"],
            "Invalid class coverage",
        )

    raw_ids, grouped_codes, news = set(), {}, set()
    with reader(release / "source_rows.csv.gz") as rows:
        for row in rows:
            sid = row["source_id"]
            require(sid and sid not in raw_ids, f"Repeated source row {sid}")
            raw_ids.add(sid)
            if row["eligible_for_grouping"] == "1":
                grouped_codes[sid] = row["DDC"]
                if row["ag_official_split"]:
                    news.add(sid)
            else:
                require(
                    row["eligible_for_grouping"] == "0" and row["reason"],
                    f"Invalid source decision for {sid}",
                )
    require(
        len(raw_ids) == summary["raw_rows"]
        and len(grouped_codes) == summary["group_input_rows"]
        and len(raw_ids) - len(grouped_codes) == summary["quarantined_before_grouping"],
        "Raw source ledger does not reconcile",
    )

    represented, outcomes = set(), {}
    with reader(release / "group_members.csv.gz") as rows:
        for row in rows:
            wid, sid = row["work_id"], row["source_id"]
            require(
                grouped_codes.pop(sid, None) == row["DDC"], f"Unexpected member {sid}"
            )
            accepted = wid in works
            decision = row["decision"]
            require(
                decision == ("eligible" if accepted else "quarantine"),
                f"Unreconciled work {wid}",
            )
            reason = row["reason"]
            require(bool(reason) != accepted, f"Unexpected reason for {wid}")
            outcome = reason or "eligible"
            require(
                outcomes.setdefault(wid, outcome) == outcome,
                f"Inconsistent decision for {wid}",
            )
            require(
                row["representative"] in {"0", "1"},
                f"Invalid representative flag for {sid}",
            )
            if row["representative"] == "1":
                require(
                    wid not in represented and works.get(wid) == (sid, row["DDC"]),
                    f"Incorrect representative for {wid}",
                )
                represented.add(wid)
    require(
        not grouped_codes and represented == works.keys(), "Incomplete group ledger"
    )
    require(
        Counter(outcomes.values()) == summary["group_outcomes"], "Group totals differ"
    )
    with reader(release / "works.csv.gz") as rows:
        for row in rows:
            require(
                (row["source_id"] in news) == (row["source"] == "AG News"),
                f"Source provenance mismatch for {row['work_id']}",
            )

    with reader(HERE / "reference/review.csv") as rows:
        restored = {
            (r["id"], r["ddc"], r["record_id"]) for r in rows if r["decision"] == "恢复"
        }
    with reader(release / "catalogue_verified.csv") as rows:
        catalogue = list(rows)
    observed = {(r["作品ID"], r["DDC"], r["馆藏编号"]) for r in catalogue}
    require(
        observed == restored
        and len(observed) == len(catalogue) == summary["catalogue_verified"]
        and all(r["分类依据"] and r["Title"] and r["description"] for r in catalogue),
        "Catalogue records differ from reviewed decisions",
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path, default=HERE.parent / "data/cleaned_v3_1")
    result = verify(cli.parse_args().release)
    print(
        f"Verified {result['works']:,} works, {result['represented_classes']} classes, "
        f"{result['catalogue_verified']} catalogue records and {result['raw_rows']:,} source rows."
    )
