"""Normalization and deterministic CSV I/O for the cleaned corpus."""

import csv
import gzip
import re
import unicodedata
from contextlib import contextmanager


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


@contextmanager
def reader(p):
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8-sig", newline="") as f:
        yield csv.DictReader(f)


@contextmanager
def writer(p, fields):
    if p.suffix == ".gz":
        import io

        with (
            open(p, "wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=4) as gz,
            io.TextIOWrapper(gz, encoding="utf-8-sig", newline="") as f,
        ):
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            yield w
    else:
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            yield w
