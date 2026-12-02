"""Fingerprint complete AG News texts; parquet is needed only to rebuild this index."""

import argparse
import csv
import gzip
import hashlib
import html
import re
import unicodedata
from pathlib import Path

REVISION = "eb185aade064a813bc0b7f42de02595523103ca4"
ENTITY = re.compile(
    r"(?<!&)(#(?:[0-9]{2,5}|x[0-9a-fA-F]{2,4});|quot;|apos;|amp;|lt;|gt;)"
)
# Mirror the upstream treatment of angle-bracket markup, including wire stock tickers.
HTML_TAG = re.compile(r"<[^<>]*>")
# The upstream cleaner strips leading '#' from either spreadsheet field.
LEADING_ENTITY = re.compile(r"(?<![\w&#])(34|38|39|133|145|146|147|148|150|151|160);")
NON_WORD = re.compile(r"[\W_]+")
REFERENCE = Path(__file__).with_name("reference") / "ag_news_fingerprints.tsv.gz"


def fingerprint(text):
    # Both fields are required by the caller. Preserve every letter and digit.
    decoded = html.unescape(ENTITY.sub(r"&\1", LEADING_ENTITY.sub(r"#\1;", text)))
    decoded = HTML_TAG.sub(" ", decoded)
    compact = NON_WORD.sub("", unicodedata.normalize("NFC", decoded).casefold())
    if len(compact) < 70:
        return None
    return hashlib.sha256(compact.encode()).hexdigest()


def load_index(path=REFERENCE):
    with gzip.open(path, "rt", encoding="ascii", newline="") as f:
        return {
            r["sha256"]: (r["source"], r["row"])
            for r in csv.DictReader(f, delimiter="\t")
        }


def build(folder, out):
    import pyarrow.parquet as pq

    expected = {
        "train": "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
        "test": "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    }
    index = {}
    for split, size in [("train", 120000), ("test", 7600)]:
        with (folder / f"{split}.parquet").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[split]:
                raise ValueError(f"Unexpected AG News {split} snapshot")
        data = pq.read_table(folder / f"{split}.parquet", columns=["text"])
        if data.num_rows != size:
            raise ValueError(f"Unexpected AG News {split} size: {data.num_rows}")
        for n, text in enumerate(data.column("text").to_pylist(), 1):
            h = fingerprint(text)
            if h:
                index.setdefault(h, (split, n))
    import io

    with (
        open(out, "wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as z,
        io.TextIOWrapper(z, encoding="ascii", newline="") as f,
    ):
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["sha256", "source", "row"])
        for key in sorted(index):
            w.writerow([key, *index[key]])
    print(len(index), "distinct news fingerprints")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    build(a.folder, a.out)
