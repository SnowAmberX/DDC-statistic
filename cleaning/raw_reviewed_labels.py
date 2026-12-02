"""Pinned source evidence for four reviewed dictionary works with incompatible language labels."""

import re
from collections import Counter
from pathlib import Path

from records import reader

REFERENCE = Path(__file__).with_name("reference") / "dictionary_label_review.csv"
DICTIONARY_REASON = "词典题名语言与上游三级码不符"
FIELDS = (
    "review_id",
    "v2_work_id",
    "source_id",
    "raw_DDC",
    "raw_text_sha256",
    "title",
    "indexed_language",
    "named_languages",
    "evidence_url",
    "evidence_scope",
)
EXPECTED_MEMBERS = {
    "larousse-french": 2,
    "larousse-spanish": 1,
    "milet-arabic": 1,
    "milet-french": 1,
}


def reference_rows(path):
    with reader(path) as table:
        if tuple(table.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected dictionary review header")
        rows = list(table)
    works = {}
    origins = set()
    for row in rows:
        rid, wid, uid = row["review_id"], row["v2_work_id"], row["source_id"]
        if (
            rid not in EXPECTED_MEMBERS
            or not re.fullmatch(r"W[0-9a-f]{24}", wid or "")
            or not re.fullmatch(r"[^#]+\.xlsx#[^#]+#[1-9][0-9]*", uid or "")
            or uid in origins
            or not re.fullmatch("[0-9]{3}", row["raw_DDC"])
            or not re.fullmatch("[0-9a-f]{64}", row["raw_text_sha256"])
            or not all(
                row[k]
                for k in (
                    "title",
                    "named_languages",
                    "indexed_language",
                    "evidence_scope",
                )
            )
            or works.setdefault(rid, wid) != wid
        ):
            raise ValueError("Malformed or duplicate dictionary review entry")
        origins.add(uid)
    counts = Counter(row["review_id"] for row in rows)
    label_keys = {(row["raw_text_sha256"], row["raw_DDC"]) for row in rows}
    if (
        counts != EXPECTED_MEMBERS
        or len(set(works.values())) != len(works)
        or len(label_keys) != len(rows)
    ):
        raise ValueError("Missing or ambiguous reviewed dictionary works")
    return rows


def load_reviewed_labels(path=REFERENCE):
    return frozenset(
        (bytes.fromhex(r["raw_text_sha256"]), r["raw_DDC"])
        for r in reference_rows(path)
    )
