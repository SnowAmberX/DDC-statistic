"""Detect explicit Dewey class numbers in model input; preserve ordinary subject terms."""

import re

# Look at the integer part only. Four-digit years, ISBNs, MARC indicators and
# such edition numbers as "DDC 23" must not be interpreted as section codes.
NUMBER = r"(?P<section>[0-9]{3})(?:[./][0-9/]+)?(?![0-9A-Za-z])"
SUBJECT = r"(?:DDC|Dewey(?:\s+Decimal)?(?:\s+(?:Classification|System|Class))?)"
FIELD = r"(?:\s+(?:class(?:ification)?\s+)?(?:number|no\.?|code))?"
PREFIXES = (
    # An isolated catalogue heading at the start of a field or metadata line.
    r"(?:^|[\n\r|;])\s*" + SUBJECT + FIELD + r"\s*[:=]\s*",
    # MARC21 flat displays, including indicators and subfield a.
    r"(?:^|[\s|;])(?:MARC\s*|=)?082\s+(?:[0-9#\\]{1,2}\s*)?[$‡|]a\s*",
    # XML may serialize the attributes in any order.
    r"""<datafield\b(?=[^>]*\btag=['"]082['"])[^>]*>\s*<subfield\b(?=[^>]*\bcode=['"]a['"])[^>]*>\s*""",
)
EXPLICIT = [re.compile(prefix + NUMBER, re.I) for prefix in PREFIXES]
# American Cataloging-in-Publication convention, e.g. 005.13/3--dc23.
EXPLICIT.append(
    re.compile(
        r"(?<![\w.,])" + NUMBER + r"\s*(?:--|[–—])\s*dc\s*(?:1[0-9]|2[0-9])\b", re.I
    )
)
MENTION = re.compile(r"\b" + SUBJECT + FIELD + r"\s*(?:[:=#]\s*)?" + NUMBER, re.I)
CALL_NUMBER = re.compile(r"\bcall\s+number\s*[:=]\s*" + NUMBER, re.I)
CODE_ONLY = re.compile(r"^\s*" + NUMBER + r"[\s./:]*$")
EXPLICIT_RULE = "编目字段直接给出目标DDC"
CONFLICT_RULE = "编目字段与目标DDC不同"
MENTION_RULE = "正文提及分类号，需判断是否指本作品"


def inspect(title, abstract, code):
    """Return (action, rule, input excerpt) for each specific catalogue cue."""
    hits = []
    for field, text in (("Title", title), ("abstract", abstract)):
        matches = []
        for pattern in EXPLICIT:
            for match in pattern.finditer(text):
                action, reason = (
                    ("exclude", EXPLICIT_RULE)
                    if match["section"] == code
                    else ("review", CONFLICT_RULE)
                )
                matches.append((match, action, reason))
        strict_spans = [m.span() for m, _, _ in matches]
        for pattern in (MENTION, CALL_NUMBER, CODE_ONLY):
            for match in pattern.finditer(text):
                if not any(
                    a < match.end() and match.start() < b for a, b in strict_spans
                ):
                    matches.append((match, "review", MENTION_RULE))
        for match, action, reason in matches:
            fragment = text[max(0, match.start() - 20) : match.end() + 25]
            finding = (action, reason, f"{field} · {' '.join(fragment.split())}")
            if finding not in hits:
                hits.append(finding)
    return hits
