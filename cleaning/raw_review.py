"""Compile the 50 curated work identities once; verify their catalogue evidence offline."""

import gzip
import json
from pathlib import Path

from records import norm, reader, writer

REFERENCE = Path(__file__).with_name("reference")
SPECIAL_FIELDS = ["作品ID", "DDC", "Title", "description", "馆藏编号", "分类依据"]


def load_review(special_file, resolved):
    """Join reviewed decisions to original title/body fields read in this build."""
    if set(resolved) != set(range(1, 51)):
        raise ValueError("Missing original text for reviewed decisions")
    with gzip.open(REFERENCE / "catalogue.jsonl.gz", "rt", encoding="utf-8") as stream:
        evidence = {r["作品ID"]: r for r in map(json.loads, stream)}
    identities = []
    with (
        reader(REFERENCE / "review.csv") as rows,
        writer(special_file, SPECIAL_FIELDS) as out,
    ):
        for r in rows:
            i = int(r["id"])
            title, body = resolved[i]
            titles = {title}
            if r["decision"] == "恢复":
                record = next(
                    rec
                    for rec in evidence[i]["候选馆藏记录"]
                    if rec["rid"] == r["record_id"]
                )
                if not any(
                    x["v"] and any(v.startswith(r["ddc"]) for v in x["a"])
                    for x in record["ddc"]
                ):
                    raise ValueError(f"Missing matching MARC 082 record for {i}")
                titles.update(record["main"] + record["title"])
                out.writerow(
                    dict(
                        zip(
                            SPECIAL_FIELDS,
                            [
                                i,
                                r["ddc"],
                                title,
                                body,
                                r["record_id"],
                                r["catalogue_url"],
                            ],
                            strict=True,
                        )
                    )
                )
            elif r["decision"] != "排除":
                raise ValueError(f"Unknown catalogue decision for {i}")
            identities.append(
                (
                    str(i),
                    r["ddc"],
                    title,
                    body,
                    sorted(t for t in titles if norm(t)),
                )
            )
    if len(identities) != 50:
        raise ValueError("Expected all 50 curated decisions")
    return identities
