"""Identify unresolved bare-title / subtitled-title collisions before sampling."""

import sys
from collections import defaultdict
from itertools import chain
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cleaning"))
from cross_overlap import ARTICLE, BYLINE, QUALIFIER, SUBTITLE, plain


def subtitle_quarantine(works, catalogue):
    """Return every ordinary work in a bucket containing both title forms."""
    buckets = defaultdict(list)
    forms = defaultdict(set)
    for row in chain(works, catalogue):
        title = BYLINE.split(QUALIFIER.sub(" ", row["Title"]), 1)[0]
        parts = SUBTITLE.split(title, 1)
        stem = ARTICLE.sub("", plain(parts[0]))
        if not stem:
            continue
        forms[stem].add(len(parts) == 2 and bool(plain(parts[1])))
        if "work_id" in row:
            buckets[stem].append(row["work_id"])
    return {
        wid: stem
        for stem, observed in forms.items() if len(observed) == 2
        for wid in buckets[stem]
    }
