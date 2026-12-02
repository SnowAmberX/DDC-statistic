"""Compare normalized bibliographic titles for work grouping."""

import re
import unicodedata
from difflib import SequenceMatcher

from records import norm

ARTICLE = re.compile(r"^(?:the|an|a) ")
QUALIFIER = re.compile(
    r"\[(?:electronic resource|electronic book|microform|videorecording|sound recording)\]",
    re.I,
)
BYLINE = re.compile(r"\s[/／]\s")
SUBTITLE = re.compile(r"\s*[:：]\s*")


def plain(text):
    decomposed = unicodedata.normalize("NFKD", text)
    return norm("".join(ch for ch in decomposed if not unicodedata.combining(ch)))


def title_keys(title):
    base = BYLINE.split(QUALIFIER.sub(" ", title), 1)[0]
    full = ARTICLE.sub("", plain(base))
    main = ARTICLE.sub("", plain(SUBTITLE.split(base, 1)[0]))
    # A common short title creates very large buckets of unrelated works.
    keys = {x for x in (full, main) if len(x.split()) >= 3 and len(x) >= 16}
    return full, keys


def title_close(a, b):
    if min(len(a), len(b)) < 12:
        return False
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if len(short.split()) >= 4 and long.startswith(short + " "):
        return True
    if min(len(a), len(b)) * 100 < 80 * max(len(a), len(b)):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90
