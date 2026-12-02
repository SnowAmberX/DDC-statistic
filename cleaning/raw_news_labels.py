"""Trace AG News official topics and historical DDC_Level2 observations for the fixed corpus.

The runtime reader uses the shipped metadata only. Recreating it additionally
requires the two pinned public parquet files, the historical XLSX, pyarrow and
openpyxl. The workbook's physical Excel row is retained for each observation.
"""

import argparse
import csv
import gzip
import hashlib
import html
import io
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from news_reference import fingerprint, load_index

REFERENCE = Path(__file__).with_name("reference") / "ag_news_label_provenance.csv.gz"
HISTORICAL_SHA256 = "3dd398de2a2d0cbaba19d6d32f608f198a28fcb8f106905e7837d5ed3f7e672a"
OFFICIAL_HASHES = {
    "train": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
    "test": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
}
TOPICS = ("World", "Sports", "Business", "Sci/Tech")
FIELDS = (
    "official_split",
    "official_row",
    "official_records",
    "historical_observations",
    "verbatim_conflict_keys",
    "presentation_conflict_keys",
)
PRESENTATION_TAG = re.compile(
    r"</?(?:p|br|b|i|em|strong)(?:\s[^<>]*)?\s*/?>", re.IGNORECASE
)
WIRE_BREAK = re.compile(r"(?<=[a-zA-Z0-9\s,.])\\(?=[a-zA-Z\s])")


def presented(text):
    # Compare whole fields; preserve tickers, substantive punctuation, numbers and word boundaries.
    rendered = PRESENTATION_TAG.sub(" ", html.unescape(text))
    return " ".join(
        unicodedata.normalize("NFC", WIRE_BREAK.sub(" ", rendered)).casefold().split()
    )


def pair_digest(title, body):
    return hashlib.sha256((title + "\0" + body).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class NewsLabelEvidence:
    official_records: tuple
    historical_observations: tuple
    verbatim_keys: frozenset
    presentation_keys: frozenset

    @property
    def official_topics(self):
        return tuple(sorted({TOPICS[x[2]] for x in self.official_records}))

    @property
    def historical_codes(self):
        return tuple(sorted({x[2] for x in self.historical_observations}))

    @property
    def historical_rows(self):
        return tuple(x[0] for x in self.historical_observations)

    @property
    def conflicting_verbatim(self):
        return bool(self.verbatim_keys)

    @property
    def conflicting_presentation(self):
        return bool(self.presentation_keys)

    def conflict_kind(self, title, abstract):
        if self.verbatim_keys and pair_digest(title, abstract) in self.verbatim_keys:
            return "verbatim"
        if (
            self.presentation_keys
            and pair_digest(presented(title), presented(abstract))
            in self.presentation_keys
        ):
            return "presentation"
        return ""


def load_news_labels(path=REFERENCE):
    result = {}
    with gzip.open(path, "rt", encoding="ascii", newline="") as source:
        rows = csv.DictReader(source)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected AG News provenance schema")
        for row in rows:
            key = row["official_split"], row["official_row"]
            original = tuple(
                (split, int(n), int(label))
                for split, n, label in (
                    entry.split(":") for entry in row["official_records"].split()
                )
            )
            history = tuple(
                (int(n), first, second)
                for n, first, second in (
                    entry.split(":") for entry in row["historical_observations"].split()
                )
            )
            if (
                key in result
                or not original
                or key != (original[0][0], str(original[0][1]))
            ):
                raise ValueError(f"Repeated or invalid canonical AG identity: {key}")
            if any(
                split not in OFFICIAL_HASHES or not 0 <= label < len(TOPICS)
                for split, _, label in original
            ):
                raise ValueError(f"Invalid official news row: {key}")
            result[key] = NewsLabelEvidence(
                original,
                history,
                frozenset(row["verbatim_conflict_keys"].split()),
                frozenset(row["presentation_conflict_keys"].split()),
            )
    return result


def verify_file(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch: {path}")


def conflict_keys(records, normalize):
    observed = defaultdict(set)
    for _, _, code, title, body in records:
        observed[pair_digest(normalize(title), normalize(body))].add(code)
    return " ".join(sorted(key for key, codes in observed.items() if len(codes) > 1))


def build(official_dir, historical_file, output):
    import openpyxl
    import pyarrow.parquet as pq

    if output.exists():
        raise FileExistsError(output)
    verify_file(historical_file, HISTORICAL_SHA256)
    original, historical = defaultdict(list), defaultdict(list)
    for split, expected in OFFICIAL_HASHES.items():
        path = official_dir / f"{split}.parquet"
        verify_file(path, expected)
        table = pq.read_table(path, columns=["text", "label"]).to_pydict()
        for n, (text, label) in enumerate(
            zip(table["text"], table["label"], strict=True), 1
        ):
            key = fingerprint(text)
            if key:
                original[key].append((split, n, label))
    canonical = load_index()
    if canonical != {
        key: (records[0][0], str(records[0][1])) for key, records in original.items()
    }:
        raise ValueError("Public corpus differs from the shipped AG fingerprint lookup")
    workbook = openpyxl.load_workbook(historical_file, read_only=True, data_only=False)
    try:
        if workbook.sheetnames != ["AG_news_train_with_DDC_Hierarch"]:
            raise ValueError("Unexpected historical AG workbook sheets")
        records = iter(workbook.active.values)
        header = next(records)
        if (
            set(header) != {"Title", "Description", "DDC_Level1", "DDC_Level2"}
            or len(header) != 4
        ):
            raise ValueError("Unexpected historical AG workbook columns")
        for n, record in enumerate(records, 2):
            row = dict(zip(header, record, strict=True))
            title, body = row["Title"], row["Description"]
            if not isinstance(title, str) or not isinstance(body, str):
                continue
            key = fingerprint(title + " " + body)
            if key in canonical:
                first, second = str(row["DDC_Level1"]), str(row["DDC_Level2"])
                if not all(re.fullmatch(r"[0-9]{3}", s) for s in (first, second)):
                    raise ValueError(f"Unexpected historical label on row {n}")
                historical[key].append((n, first, second, title, body))
    finally:
        workbook.close()
    with (
        output.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as out,
        io.TextIOWrapper(out, encoding="ascii", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for key, refs in original.items():
            history = historical.get(key, ())
            distinct_codes = {record[2] for record in history}
            has_disagreement = len(distinct_codes) > 1
            writer.writerow(
                (
                    refs[0][0],
                    refs[0][1],
                    " ".join(f"{s}:{n}:{c}" for s, n, c in refs),
                    " ".join(f"{n}:{l1}:{l2}" for n, l1, l2, _, _ in history),
                    conflict_keys(history, lambda s: s) if has_disagreement else "",
                    conflict_keys(history, presented) if has_disagreement else "",
                )
            )
    return len(original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--historical-workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.official_dir, args.historical_workbook, args.output))
