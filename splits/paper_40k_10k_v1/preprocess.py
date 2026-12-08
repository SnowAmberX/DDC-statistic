"""Deterministic text preprocessing and quality screening for paper_40k_10k_v2."""

import re
import unicodedata

# Trailing edition / volume qualifiers outside parentheses.
TRAILING_EDITION_VOL = re.compile(
    r"(?:,\s*|\s+)(?:"
    r"(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|revised|updated|expanded|anniversary)\s+(?:ed(?:ition)?\.?)"
    r"|(?:vol(?:ume)?|book|part|pt)\.?\s*(?:\d+|[ivxlcdm]+)"
    r")\s*[/.,;:!?]*$",
    re.I,
)
SUBTITLE_SPLIT = re.compile(r"\s*(?:[:：;]|[-–—]{1,2}\s+|\s+[-–—/]\s+)\s*")
LEADING_ARTICLE = re.compile(r"^(?:the|an|a)\s+")

# Sentence-ending punctuation glued directly to the next sentence's capitalized word
# (including 2-letter words like He/It/To/In/We and standalone I), plus closing quote/paren.
GLUED_SENTENCE = re.compile(
    r"(?<![A-Z])(?<=[a-z0-9])([.!?])(?=(?:[A-Z][a-z]+|I(?:\s|['’])))"
)
GLUED_QUOTE = re.compile(
    r'(?<=[.!?])(["”’\)\]])(?=(?:[A-Z][a-z]+|I(?:\s|[\'’])))'
)

# Protected spans: URLs, emails, domains (including modern TLDs), and multi-dot code identifiers.
PROTECTED_SPAN = re.compile(
    r"(?:"
    r"https?://\S+"
    r"|www\.\S+"
    r"|\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b"
    r"|\b[a-zA-Z0-9-]+\.(?:com|org|net|edu|gov|io|co|uk|de|fr|ca|au|us|info|biz|tv|me|ai|app|dev|cloud|org\.uk|co\.uk)\b"
    r"|\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){2,}\b"
    r")",
    re.I,
)
PROTECTED_ABBREV = re.compile(
    r"\b(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|Inc|Ltd|Co|Vol|No|Fig|Ch|Ed|Rev|Ph\.D|M\.A|B\.A|U\.S|U\.K)$"
)
TITLECASE_LEFT = re.compile(r"(?:^|[\s(\[\"“‘])([A-Z][a-z]{1,24})$")
COMMON_SENTENCE_STARTERS = frozenset(
    {
        "I", "The", "This", "That", "These", "Those", "It", "Its", "He", "His", "She", "Her",
        "They", "Their", "We", "Our", "You", "Your", "In", "On", "At", "For", "From",
        "With", "Without", "By", "As", "To", "Of", "An", "A", "When", "While", "After",
        "Before", "During", "Through", "Under", "Over", "Between", "Into", "But", "And",
        "Or", "Yet", "So", "If", "Although", "Though", "Because", "Since", "However",
        "Moreover", "Furthermore", "Today", "Now", "Here", "There", "Then", "Once",
        "One", "Two", "Three", "New", "Each", "Every", "All", "Some", "Many", "Most",
        "More", "Other", "Such", "Both", "What", "Who", "How", "Why", "Where", "First",
        "Second", "Third", "Set", "Based", "Written", "Featuring", "Includes", "Including",
        "Covering", "Designed", "Filled", "Packed", "Drawing", "Exploring", "Using",
        "Praise", "About", "Reviews", "Review", "Also", "Still", "Even", "Only", "Just",
        "Whether", "Until", "Unless", "Rather", "Instead", "Finally", "Ultimately",
    }
)

# High-precision author biography screening.
BIO_HEADER_START = re.compile(
    r"^\s*(?:about the author|author biography|author bio)\b", re.I
)
BIO_HEADER_MID = re.compile(
    r"\b(?:about the author|author biography|author bio)\s*[:.]", re.I
)
STRONG_BIO_CUE = re.compile(
    r"\b(?:"
    r"(?:is|was)\s+(?:the\s+|an?\s+)?(?:author|co-?author|editor)\s+of\b"
    r"|(?:is|was)\s+(?:an?\s+)?(?:(?:associate|assistant|emeritus|distinguished|adjunct|visiting|clinical)\s+)?professor\s+of\b"
    r"|(?:is|was)\s+(?:an?\s+)?(?:(?:award-winning|bestselling|acclaimed|freelance|travel|popular|prolific|noted|renowned)\s+){0,2}(?:novelist|poet|journalist|historian|playwright|biographer|columnist|writer|author)\b"
    r"|(?:he|she)\s+(?:teaches|taught)\s+(?:at|in)\b"
    r"|received\s+(?:his|her|their)\s+(?:ph\.?d|doctorate|m\.?a|b\.?a|m\.?f\.?a|j\.?d)\b"
    r"|has\s+written\s+(?:more\s+than|over|several|many|numerous|\d+)\s+(?:books|novels|titles|articles)\b"
    r"|(?:his|her)\s+(?:previous\s+|other\s+)?(?:books|novels|works)\s+include\b"
    r")",
    re.I,
)
SUPPORTING_BIO_CUE = re.compile(
    r"\b(?:he|she)\s+(?:lives|resides|currently\s+lives)\s+(?:in|with|near)\b", re.I
)
BOOK_SYNOPSIS_CUE = re.compile(
    r"\b(?:"
    r"this\s+(?:book|volume|text|guide|edition|study|work|handbook|anthology|collection|manual|monograph)"
    r"|chapters?|examines?|explores?|introduces?|analyzes?|analyses?|discusses?"
    r"|presents?|covers?|describes?|offers?|provides?|narrates?|tells\s+the\s+story"
    r")\b",
    re.I,
)

TRAILING_ELLIPSIS = re.compile(r"(?:\.{3}|…)\s*$")
SENTENCE_END_PUNCT = re.compile(r'[.!?"”’\)\]]\s*$')
DANGLING_TAIL = re.compile(
    r"(?:,\s*$|\b(?:for|of|the|a|an|to|in|with|and|or|but|from|on|at|by|as|that|which|who|into|about|their|his|her|its|our|your)\s*$)",
    re.I,
)
LONG_ALPHA_TOKEN = re.compile(r"\b[a-zA-Z]{28,}\b")

BRACKET_PAIRS = {")": "(", "]": "[", "）": "（", "】": "【"}


def norm(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _strip_one_balanced_suffix(text: str) -> str | None:
    """Strip one balanced trailing (...), [...], （...）, or 【...】 group (supports nesting)."""
    s = text.rstrip(" \t\r\n/.,;:!?")
    if not s or s[-1] not in BRACKET_PAIRS:
        return None
    close_ch = s[-1]
    open_ch = BRACKET_PAIRS[close_ch]
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        ch = s[idx]
        if ch == close_ch:
            depth += 1
        elif ch == open_ch:
            depth -= 1
            if depth == 0:
                if len(s) - idx > 180:
                    return None
                prefix = s[:idx].rstrip()
                if prefix and norm(prefix):
                    return prefix
                return None
    return None


def strip_series_suffix(title: str) -> str:
    """Recursively strip balanced trailing series/edition/volume qualifiers."""
    current = title.strip()
    while True:
        stripped = _strip_one_balanced_suffix(current)
        if stripped is not None:
            current = stripped
            continue
        ed_match = TRAILING_EDITION_VOL.search(current)
        if ed_match:
            candidate = current[: ed_match.start()].strip()
            if candidate and norm(candidate):
                current = candidate
                continue
        break
    return current


def principal_title_key(title: str) -> str:
    """Normalized main title before colon/semicolon/dash/slash subtitles and series/edition suffixes."""
    base = strip_series_suffix(title)
    main = SUBTITLE_SPLIT.split(base, maxsplit=1)[0]
    main = strip_series_suffix(main)
    key = norm(main)
    if key:
        stripped = LEADING_ARTICLE.sub("", key)
        if stripped:
            key = stripped
    return key


def repair_glued_text(text: str) -> tuple[str, int]:
    """Insert missing spaces after sentence-ending punctuation glued to the next word.

    Protects URLs, emails, domain names, multi-dot code identifiers, abbreviations,
    and TitleCase brand names (e.g. Bright.Bazaar, Hello!Lucky).
    Returns (repaired_text, number_of_insertions).
    """
    if not text:
        return text, 0
    protected_spans = [m.span() for m in PROTECTED_SPAN.finditer(text)]

    def in_protected(pos: int) -> bool:
        for start, end in protected_spans:
            if start <= pos < end:
                return True
        return False

    fixes = 0

    def repl_sent(match: re.Match[str]) -> str:
        nonlocal fixes
        pos = match.start()
        if in_protected(pos):
            return match.group(0)
        prefix = text[max(0, pos - 28) : pos]
        if PROTECTED_ABBREV.search(prefix):
            return match.group(0)
        # Protect TitleCase.BrandName / Hello!Lucky unless right side is a standard sentence starter.
        if TITLECASE_LEFT.search(prefix):
            right_m = re.match(r"[A-Z][a-z]*", text[match.end() :])
            right_word = right_m.group(0) if right_m else ""
            if right_word and right_word not in COMMON_SENTENCE_STARTERS:
                return match.group(0)
        fixes += 1
        return match.group(1) + " "

    repaired = GLUED_SENTENCE.sub(repl_sent, text)

    # Second pass: closing quote/paren glued directly to next capitalized sentence starter.
    protected_spans2 = [m.span() for m in PROTECTED_SPAN.finditer(repaired)]

    def repl_quote(match: re.Match[str]) -> str:
        nonlocal fixes
        pos = match.start()
        for start, end in protected_spans2:
            if start <= pos < end:
                return match.group(0)
        fixes += 1
        return match.group(1) + " "

    repaired = GLUED_QUOTE.sub(repl_quote, repaired)
    return repaired, fixes


def is_author_bio(abstract: str) -> bool:
    """Detect abstracts that are predominantly an author biography rather than a book summary."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract.strip()) if s.strip()]
    if not sents:
        return False
    strong_sents = sum(1 for s in sents if STRONG_BIO_CUE.search(s))
    bio_sents = sum(
        1 for s in sents if STRONG_BIO_CUE.search(s) or SUPPORTING_BIO_CUE.search(s)
    )
    ratio = bio_sents / len(sents)
    if BIO_HEADER_START.search(abstract):
        return ratio >= 0.50 or len(sents) <= 4 or not BOOK_SYNOPSIS_CUE.search(abstract)
    if strong_sents == 0:
        return False
    if BOOK_SYNOPSIS_CUE.search(abstract):
        return False
    return ratio >= 0.60


def has_mixed_author_bio(abstract: str) -> bool:
    """Detect mid-abstract 'About the author:' section appended to a book summary."""
    m = BIO_HEADER_MID.search(abstract)
    return bool(m and m.start() >= 60)


def is_hard_truncated(abstract: str) -> bool:
    """Detect mid-sentence hard truncation (e.g., 600-char cutoff or dangling preposition/comma)."""
    s = abstract.strip()
    if not s or TRAILING_ELLIPSIS.search(s) or SENTENCE_END_PUNCT.search(s):
        return False
    return (585 <= len(s) <= 605) or bool(DANGLING_TAIL.search(s))


def has_glued_long_token(text: str) -> bool:
    """Detect unfixable concatenated tokens (>=28 chars with camel boundary, or >=35 alpha)."""
    cleaned = PROTECTED_SPAN.sub(" ", text)
    for token in LONG_ALPHA_TOKEN.findall(cleaned):
        if len(token) >= 35 or re.search(r"[a-z][A-Z]", token):
            return True
    return False


def inspect_quality(title: str, abstract: str) -> tuple[str, ...]:
    """Return sorted quality flags for a preprocessed (title, abstract) pair."""
    flags = []
    if is_author_bio(abstract):
        flags.append("author_bio")
    elif has_mixed_author_bio(abstract):
        flags.append("mixed_author_bio")
    if TRAILING_ELLIPSIS.search(abstract):
        flags.append("trailing_ellipsis")
    elif is_hard_truncated(abstract):
        flags.append("hard_truncation")
    if has_glued_long_token(abstract) or has_glued_long_token(title):
        flags.append("glued_long_token")
    return tuple(sorted(flags))
