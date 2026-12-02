"""Recover curated catalogue identities from exact original-source coordinates."""

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from raw_sources import REVISION, iter_source_rows
from records import reader, writer

REFERENCE = Path(__file__).with_name("reference")
WITNESSES = REFERENCE / "raw_catalogue_rows.csv"
FIELDS = [
    "id",
    "path",
    "sheet",
    "row",
    "blob",
    "raw_code",
    "method",
    "title_sha256",
    "abstract_sha256",
    "verbatim_matches",
]


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def catalogue_pair(title, body):
    """All 50 adjudicated pairs are present verbatim, including their whitespace."""
    return title, body


def load_witnesses(path=WITNESSES):
    with reader(path) as rows:
        if rows.fieldnames != FIELDS:
            raise ValueError("Unexpected raw catalogue witness header")
        witnesses = {}
        ids = set()
        for r in rows:
            i = int(r["id"])
            uid = f"{r['path']}#{r['sheet']}#{int(r['row'])}"
            if uid in witnesses or i in ids or r["method"] != "verbatim":
                raise ValueError(f"Invalid raw catalogue reference: {uid}")
            witnesses[uid] = r
            ids.add(i)
    if ids != set(range(1, 51)):
        raise ValueError("Expected raw coordinates for exactly 50 catalogue identities")
    return witnesses


def collect_witness(raw, witnesses, resolved):
    """Populate resolved[id] = (original title, original abstract) in the ingestion pass."""
    witness = witnesses.get(raw.uid)
    if witness is None:
        return
    i = int(witness["id"])
    title, body = catalogue_pair(raw.title, raw.abstract)
    if (
        i in resolved
        or raw.raw_code != witness["raw_code"]
        or digest(title) != witness["title_sha256"]
        or digest(body) != witness["abstract_sha256"]
    ):
        raise ValueError(f"Raw catalogue reference differs at {raw.uid}")
    resolved[i] = (title, body)


class CatalogueWitnessMatcher:
    """Resolve all pinned catalogue anchors in one streaming pass."""

    def __init__(self, witnesses, revision=REVISION):
        self.witnesses = witnesses
        self.revision = revision
        self.resolved = {}
        self.by_table = defaultdict(dict)
        if revision != REVISION:
            for uid, w in witnesses.items():
                table = self.by_table[w["path"], w["sheet"], w["raw_code"]]
                key = w["title_sha256"], w["abstract_sha256"]
                if key in table:
                    raise ValueError(
                        "Duplicate catalogue anchors in the same source table"
                    )
                table[key] = (uid, int(w["id"]))

    def observe(self, raw):
        if self.revision == REVISION:
            witness = self.witnesses.get(raw.uid)
            if witness is None:
                return None
            collect_witness(raw, self.witnesses, self.resolved)
            return int(witness["id"]), "verbatim"

        table = self.by_table.get((raw.path, raw.sheet, raw.raw_code))
        if not table:
            return None
        match = table.get((digest(raw.title), digest(raw.abstract)))
        if match is None:
            return None
        old_uid, review_id = match
        if review_id in self.resolved:
            raise ValueError(
                f"Ambiguous catalogue match for review {review_id} at {raw.uid}"
            )
        self.resolved[review_id] = catalogue_pair(raw.title, raw.abstract)
        return review_id, ("verbatim" if raw.uid == old_uid else "verbatim_relocated")

    def verify(self, inventory):
        verify_witnesses(self.witnesses, self.resolved, inventory, self.revision)


def verify_witnesses(witnesses, resolved, inventory, revision=REVISION):
    if set(resolved) != {int(r["id"]) for r in witnesses.values()}:
        raise ValueError("Raw catalogue witnesses missing from the source tables")
    blobs = {
        r["path"]: (r["commit"], r["blob"]) for r in inventory if r["status"] == "已读"
    }
    for witness in witnesses.values():
        actual = blobs.get(witness["path"])
        # At another commit the matcher checks the exact native code and both
        # original text fields inside the pinned table irrespective of row order.
        if (
            not actual
            or actual[0] != revision
            or (revision == REVISION and actual[1] != witness["blob"])
        ):
            raise ValueError(
                f"Raw catalogue witness Git object differs: {witness['path']}"
            )


def compile_witnesses(repo, anchors_path, output):
    """Maintainer operation: locate the existing 50 decisions in all pinned input tables."""
    anchors = {}
    for line in anchors_path.read_text(encoding="utf-8").splitlines():
        decision = json.loads(line)
        key = catalogue_pair(decision["title"], decision["abstract"])
        if key in anchors:
            raise ValueError("Two catalogue decisions share the same original text")
        anchors[key] = int(decision["id"])
    inventory, hits = [], defaultdict(list)
    with tempfile.TemporaryDirectory() as work:
        for raw in iter_source_rows(repo, REVISION, Path(work), inventory):
            if (i := anchors.get(catalogue_pair(raw.title, raw.abstract))) is not None:
                hits[i].append(raw)
    if set(hits) != set(range(1, 51)):
        raise ValueError(
            f"Missing exact raw catalogue identity: {set(range(1, 51)) - set(hits)}"
        )
    files = {r["path"]: r["blob"] for r in inventory if r["status"] == "已读"}
    with writer(output, FIELDS) as w:
        for i, matches in sorted(hits.items()):
            # Prefer an eligible 3-digit source when content is identical.
            # The curated MARC classification is resolved separately from this label.
            r = min(
                matches,
                key=lambda x: (bool(x.error), x.depth != 3, x.path, x.sheet, x.row),
            )
            w.writerow(
                dict(
                    zip(
                        FIELDS,
                        [
                            i,
                            r.path,
                            r.sheet,
                            r.row,
                            files[r.path],
                            r.raw_code,
                            "verbatim",
                            digest(r.title),
                            digest(r.abstract),
                            len(matches),
                        ],
                        strict=True,
                    )
                )
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument(
        "--anchors",
        type=Path,
        required=True,
        help="Historical identities for a one-time provenance comparison",
    )
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    compile_witnesses(a.upstream, a.anchors, a.output)
