"""Recover the targeted DDC 500 review queue and join the frozen adjudications."""

import hashlib
import re


LIMIT = 28
# Prioritise general or cross-disciplinary science and explicitly listed 500
# subdivisions. A match only nominates a work for reading.
BROAD = re.compile(
    r"\b(?:natural sciences?|physical sciences?|space sciences?|general science|"
    r"women in science|women scientists|advancement of science|science festival|"
    r"festival of science|discoveries of the year|five discoveries|"
    r"scientific disciplines|across disciplines|science of superheroes)\b",
    re.I,
)
SCIENCE_TITLE = re.compile(r"\b(?:science|sciences|scientific|discoveries)\b", re.I)


def shortlist(pool):
    def rank(row):
        text = row["Title"] + " " + row["abstract"]
        tier = (
            0 if BROAD.search(text) else 1 if SCIENCE_TITLE.search(row["Title"]) else 2
        )
        tie = hashlib.sha256(
            ("ddc-ag500-review-v1:" + row["work_id"]).encode()
        ).digest()
        return tier, tie, row["work_id"]

    return sorted(pool, key=rank)[:LIMIT]


def review(pool, decisions, provenance):
    candidates = shortlist(pool)
    by_id = {r["work_id"]: r for r in decisions}
    if (
        len(decisions) != LIMIT
        or len(candidates) != LIMIT
        or set(by_id) != {r["work_id"] for r in candidates}
    ):
        raise ValueError(
            "Review decisions do not cover exactly the selected candidates"
        )
    audit = []
    for rank, work in enumerate(candidates, 1):
        decision = by_id[work["work_id"]]
        evidence = provenance[work["source_id"]]
        if (
            decision["decision"] not in {"include", "exclude", "uncertain"}
            or not decision["reason"].strip()
            or evidence["upstream_DDC"] != work["DDC"]
            or work["DDC"] != "500"
            or work["source"] != "AG News"
            or not evidence["ag_official_split"]
            or not evidence["ag_row"]
            or not evidence["official_topics"]
            or evidence["same_text_conflict"]
        ):
            raise ValueError(f"Invalid review or provenance for {work['work_id']}")
        audit.append(
            {
                "rank": rank,
                **work,
                **{
                    k: evidence[k]
                    for k in (
                        "ag_official_split",
                        "ag_row",
                        "official_topics",
                        "upstream_DDC",
                        "historical_column",
                        "within_bucket_codes",
                    )
                },
                "decision": decision["decision"],
                "reason": decision["reason"],
                "additional_evidence": decision["additional_evidence"],
            }
        )
    return audit
