"""Text and document-type evidence for the book-classification experiment.

inspect() returns (action, rule, short original-text excerpt) findings. A
review flag does not imply an incorrect DDC or remove a work by itself.
"""

import re
import unicodedata

AGENCIES = (
    "Reuters",
    "Associated Press",
    "AP",
    "AFP",
    "Canadian Press",
    "CP",
    "The Sports Network",
    "Sports Network",
    "UPI",
    "Xinhua",
    "CBC Sports Online",
)
# These online sources appear as a coordinated pair in the title and lead.
# Matching both avoids treating a book discussing a newspaper as an article.
OUTLETS = (
    "SPACE.com",
    "USATODAY.com",
    "NewsFactor",
    "Forbes.com",
    "washingtonpost.com",
    "Ziff Davis",
    "SiliconValley.com",
    "FT.com",
    "Investor's Business Daily",
    "TheDeal.com",
    "Los Angeles Times",
    "The Motley Fool",
    "Chicago Tribune",
    "BusinessWeek Online",
    "MacCentral",
    "PC World",
    "TechWeb",
    "Macworld",
)
AGENCY = "(?:" + "|".join(map(re.escape, AGENCIES)) + ")"
SOURCE = "(?:" + "|".join(map(re.escape, AGENCIES + OUTLETS)) + ")"
WIRE_LEAD = re.compile(r"^\s*" + AGENCY + r"\s+[-–—]\s+", re.IGNORECASE)
WIRE_DATELINE = re.compile(
    r"^\s*(?:[\w.,'’/ \t-]{1,80}\s+)?\(" + AGENCY + r"\)\s*[-–—]\s+", re.IGNORECASE
)
SOURCE_TITLE = re.compile(r"\s*\((" + SOURCE + r")\)\s*$", re.IGNORECASE)
SOURCE_LEAD = re.compile(r"^\s*(" + SOURCE + r")\s*[-–—]\s+", re.IGNORECASE)
CITY_DATELINE = re.compile(r"^[A-Z][A-Z .'-]{2,36}\s+[-–—]\s+\S")
WIRE_UPDATE = re.compile(r"\(Update\s*[0-9]{1,2}\)\s*$", re.IGNORECASE)

HTML_PAGE = re.compile(
    r"<(?:!doctype\s+html|meta\b[^>]{0,120}\b(?:name|content)\s*=|script\b[^>]*>)",
    re.IGNORECASE,
)
ENTITY = re.compile(
    r"(?:&?#(?:[0-9]{2,5}|[xX][0-9a-fA-F]{2,5});|\b(?:quot|amp|lt|gt);)"
)
TEMPLATE = re.compile(
    r"^(?:general books publication date\s*:|purchase of this book includes free trial access"
    r"|this scarce antiquarian book|this work has been selected by scholars as being culturally important"
    r"|this historic book may have numerous typos|please note that the content of this book primarily consists of articles)",
    re.IGNORECASE,
)
MISSING = re.compile(
    r"(?:no (?:abstract|summary|description)(?: (?:available|provided|supplied|found))?"
    r"|(?:abstract|summary|description) (?:is )?(?:not (?:available|provided|yet available)|unavailable)"
    r"|n\s*/\s*a|to be supplied|description forthcoming)[.!]?",
    re.IGNORECASE,
)
URL_ONLY = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
TRUNCATED = re.compile(
    r"(?:\[(?:\.\.\.|(?:text|description|abstract) truncated|truncated|read more)\]|…|\.{3})\s*$",
    re.IGNORECASE,
)


def _same_text(value):
    return " ".join(
        re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold())
    )


def _snippet(value, match):
    return " ".join(value[max(0, match.start() - 18) : match.end() + 44].split())[:105]


def inspect(title, abstract):
    """Identify book-domain and input-quality issues without changing source text."""
    results = []
    t, a = title.strip(), abstract.strip()
    if not a or MISSING.fullmatch(a) or URL_ONLY.fullmatch(a):
        results.append(("exclude", "空摘要或纯占位内容", a[:105]))
    elif (
        len(t) <= 2 * len(a) and len(a) <= 2 * len(t) and _same_text(t) == _same_text(a)
    ):
        results.append(("exclude", "摘要仅重复题名", a[:105]))

    # Wire datelines designate original news reports. A source name appearing
    # only inside a book description or review quotation is insufficient.
    lead = WIRE_LEAD.match(a) or WIRE_DATELINE.match(a)
    source_title = SOURCE_TITLE.search(t)
    outlet = SOURCE_LEAD.match(a) if source_title else None
    if lead or (outlet and outlet[1].casefold() == source_title[1].casefold()):
        results.append(("exclude", "通讯社或媒体新闻电头", _snippet(a, lead or outlet)))
    elif source_title or WIRE_UPDATE.search(t) or CITY_DATELINE.match(a):
        match = source_title or WIRE_UPDATE.search(t)
        excerpt = _snippet(t, match) if match else a[:90]
        results.append(("review", "疑似新闻题名或地点电头", excerpt))

    if match := HTML_PAGE.search(a):
        results.append(("review", "网页源代码残留", _snippet(a, match)))
    if match := TEMPLATE.match(a):
        results.append(("review", "出版社或扫描本套话", _snippet(a, match)))
    for field, value in (("题名", t), ("摘要", a)):
        if match := ENTITY.search(value):
            results.append(
                ("review", "HTML实体残留", field + " " + _snippet(value, match))
            )
            break
    if match := TRUNCATED.search(a):
        results.append(("review", "摘要末尾有省略或截断标志", _snippet(a, match)))
    return results
