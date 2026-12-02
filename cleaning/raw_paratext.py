"""Remove delimited catalogue fields and complete repeated commercial footers."""

import re

# Seen as standalone period-delimited fields around the literal format marker
# in the source catalogues. Ordinary occurrences in the subject text are kept.
SUBJECTS = """
African American Nonfiction|Architecture|Art|Beginning Reader|Biography & Autobiography|
Business|Chemistry|Children|Christian Fiction|Christian Nonfiction|Classic Literature|
Comic and Graphic Books|Computer Technology|Cooking & Food|Crafts|Crime|Drama|Economics|
Education|Engineering|Essays|Family & Relationships|Fantasy|Fiction|Folklore|
Foreign Language Study|Foreign Language Study - German|Games|Gardening|Gay/Lesbian|
Geography|Grammar & Language Usage|Health & Fitness|Historical Fiction|History|
Home Design & Decor|Home Design & Décor|Horror|Juvenile Fiction|Juvenile Literature|
Juvenile Nonfiction|Language Arts|Law|Literary Criticism|Literature|Mathematics|Military|
Multi-Cultural|Music|Mystery|Mythology|Nature|New Age|Nonfiction|Performing Arts|Pets|
Philosophy|Physics|Picture Book Fiction|Picture Book Nonfiction|Poetry|Politics|
Psychiatry & Psychology|Psychology|Reference|Religion & Spirituality|Romance|Science|
Science Fiction|Science Fiction & Fantasy|Self-Improvement|Short Stories|Sociology|
Sports & Recreations|Study Aids & Workbooks|Suspense|Technology|Thriller|Transportation|
Travel|True Crime|Young Adult Fiction|Young Adult Literature|Young Adult Nonfiction
"""
SUBJECT = (
    r"(?:"
    + "|".join(re.escape(s.strip()) for s in SUBJECTS.strip().split("|"))
    + r")\.|(?:Humor|LGBTQIA\+) \((?:Nonfiction|Fiction)\.\)"
)
FIELD_LIST = rf"(?:(?:{SUBJECT})(?:\s+|$))+"
LEADING_FIELDS = re.compile(rf"^(?:{FIELD_LIST})")
TRAILING_FIELDS = re.compile(rf"(?:\s+\.\s+|(?<=[.!?])\s+)(?:{FIELD_LIST})$")
FORMAT = "HTML:"

# The tail must match the full published boilerplate. Explicit sentence text
# protects summaries which cite one of these presses or discuss print history.
PRINCETON = re.compile(
    r"The\s*Princeton Legacy Library\s*uses the latest print-on-demand technology to again make available "
    r"previously out-of-print books from the distinguished backlist of Princeton University Press\. "
    r"These (?:paperback )?editions preserve the original texts of these important books while presenting them in durable "
    r"paperback(?: and hardcover)? editions\. The goal of the Princeton Legacy Library is to vastly increase "
    r"access to the rich scholarly heritage found in the thousands of books published by Princeton "
    r'University Press since its founding in 1905\.?["”]?(?:\.?\s*--(?: Publisher)?| Product details)?\s*$'
)
FORGOTTEN = re.compile(
    r"(?:About the Publisher\s*)?Forgotten Books publishes hundreds of thousands of rare and classic books\. "
    r"Find more at www\.forgottenbooks\.com\s*This book is a reproduction of an important historical work\. "
    r"Forgotten Books uses state-of-the-art technology to digitally reconstruct the work, preserving the original "
    r"format whilst repairing imperfections present in the aged copy\. In rare cases, an imperfection in the "
    r"original, such as a blemish or missing page, may be replicated in our edition\. We do, however, repair "
    r"the vast majority of imperfections successfully;? any imperfections that remain are intentionally left "
    r"to preserve the state of such historical works\.?\s*$"
)
ANTIQUARIAN = re.compile(
    r"This scarce antiquarian book is a facsimile reprint of the old original and may contain some imperfections "
    r"such as library marks and notations\. Because we believe this work is culturally important, we have made "
    r"it available as part of our commitment for protecting, preserving, and promoting the world['’]?s literature "
    r"in affordable, high quality, modern editions, that are true to their original work\.?\s*$"
)
BLACKWELL = re.compile(
    r"(?:--BOOK JACKET\.?\s*)?(?:Title )?Summary field provided by Blackwell North America, Inc\. "
    r"All Rights Reserved\.?\s*$"
)
PRICE = r"(?:US\$|CNY¥|¥|£)\d[\d,]*(?:\.\d+)?"
STORE = re.compile(
    rf"{PRICE}(?:\s+{PRICE}\s+You save\s+{PRICE})? Free delivery worldwide Available\. "
    r"Dispatched from (?:the UK|Australia) in \d+ business days? When will my order arrive\?"
    r"(?: Expected to be delivered to China by Christmas)*(?: Product details| Add to basket)?\s*$"
)
FOOTERS = (
    ("Princeton Legacy Library", PRINCETON, "移除Princeton统一发行说明"),
    ("Forgotten Books publishes", FORGOTTEN, "移除Forgotten Books统一影印说明"),
    ("This scarce antiquarian book", ANTIQUARIAN, "移除统一仿古重印说明"),
    ("Blackwell North America", BLACKWELL, "移除Blackwell书目摘要字段署名"),
    ("When will my order arrive?", STORE, "移除商品配送与到货控件"),
)


WHOLE_DESCRIPTION_REPEAT = "移除全文完全重复的第二份简介"
LEXICAL_WORD = re.compile(r"[^\W\d_]+(?:[’'‐-][^\W\d_]+)*")


def collapse_repeated_description(body):
    """Keep the original first copy when exact whitespace-separated tokens repeat."""
    while True:
        tokens = body.split()
        middle = len(tokens) // 2
        if middle < 20 or len(tokens) % 2 or tokens[:middle] != tokens[middle:]:
            return body
        # Preserve punctuation, case, quotations and internal whitespace of the first copy.
        boundary = next(
            match.end()
            for i, match in enumerate(re.finditer(r"\S+", body), 1)
            if i == middle
        )
        first = body[:boundary]
        words = LEXICAL_WORD.findall(first)
        if len(words) < 20 or len({word.casefold() for word in words}) < 15:
            return body
        body = first


def clean_description(body, *, collapse_repeats=True):
    """Return clean model text and exact transformation flags; raw rows are untouched."""
    flags = []
    if FORMAT in body:
        before, _, after = body.partition(FORMAT)
        leading = LEADING_FIELDS.match(before)
        trailing = TRAILING_FIELDS.search(after)
        if (leading and leading.end() == len(before)) or (not before and trailing):
            # This is a catalogue record with the format token at a field boundary.
            body = (after[: trailing.start()] if trailing else after).strip()
            # Many such exports append a field delimiter after the final sentence.
            if body.endswith(" ."):
                body = body[:-2].rstrip()
            flags.append("移除目录主题与HTML格式标记")
        elif leading and before.endswith(". "):
            # Some records have a review between the genre fields and the synopsis.
            # Keep that entire review; remove just the field labels and delimiter.
            review = before[leading.end() :].strip()
            if review.endswith(" ."):
                review = review[:-2].rstrip()
            body = (
                review
                + " "
                + (after[: trailing.start()] if trailing else after).strip()
            ).strip()
            flags.append("移除目录主题与HTML格式标记")
        if flags:
            body = re.sub(r'(?:(?<=["”])\s?\.\s+)HTML:\s*(?=[A-Z0-9"“])', " ", body)
    for marker, pattern, flag in FOOTERS:
        if marker in body and (match := pattern.search(body)):
            body = body[: match.start()].rstrip()
            flags.append(flag)
    single = collapse_repeated_description(body) if collapse_repeats else body
    if single != body:
        flags.append(WHOLE_DESCRIPTION_REPEAT)
    return single, tuple(flags)
