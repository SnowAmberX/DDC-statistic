"""Clean original fields before grouping, without reference to a train/test release."""

import hashlib
import html
import html.entities
import re
import unicodedata
from functools import lru_cache

import label_leak
import text_quality
from clean_encoding import inspect_text
from news_reference import fingerprint
from raw_paratext import clean_description
from records import norm
from wire_encoding import normalize_wire, wire_damage

# Only remove known presentation tags; preserve inequalities, C++, and names.
TAG = re.compile(
    r"</?(?:p|br|b|i|em|strong|div|span|li|ul|ol|sup|sub|a|h[1-6]|blockquote|small|u|hr)(?:\s+[^<>]*)?\s*/?>",
    re.IGNORECASE,
)
ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);")
FACSIMILE = "this book is a facsimile reprint and may contain imperfections such as marks notations marginalia and flawed pages"
NEWS_RULES = {"通讯社或媒体新闻电头", "疑似新闻题名或地点电头"}
NEWS_TAG = re.compile(r"</?(?:font|cite|img)(?:\s+[^<>]*)?\s*/?>", re.IGNORECASE)
TITLE_PLACEHOLDER = re.compile(
    r"(?:n\s*/\s*a|\[(?:unknown|untitled|no title)\]|(?:no title|title not)"
    r" (?:available|provided|supplied)|title unavailable)[.!]?",
    re.IGNORECASE,
)


def model_text(raw):
    value = html_decode(raw)
    if "<" in value:
        value = TAG.sub(" ", value)
    return " ".join(unicodedata.normalize("NFC", value).split())


def html_decode(raw):
    return (
        ENTITY.sub(
            lambda m: (
                html.unescape(m[0])
                if m[0].startswith("&#") or m[0][1:] in html.entities.html5
                else m[0]
            ),
            raw,
        )
        if "&" in raw
        else raw
    )


def text_digest(value):
    return hashlib.sha256(norm(value).encode()).digest()


def reviewed_author_biography(title, body):
    # book_descriptions_all13.csv, record 3537. A different synopsis of this
    # title, or a biography used for another work, needs its own evidence.
    return norm(title) == "the creator and the cosmos" and text_digest(
        body
    ) == bytes.fromhex(
        "d618ae91bb5aa9bee637963ff5dda21739075e57df4bf32260d4dd56fd38b825"
    )


class TextCleaner:
    def __init__(self, language_model, ag_index):
        self.ag_index = ag_index

        @lru_cache(maxsize=8192)
        def language(text):
            labels, scores = language_model.predict(text, k=1)
            return labels[0], float(scores[0])

        self.language = language

    def process(self, row):
        raw_title, raw_body = row.title, row.abstract
        title, body = model_text(raw_title), model_text(raw_body)
        ag = self.ag_index.get(fingerprint(raw_title + " " + raw_body))
        if not ag and (title != raw_title or body != raw_body):
            ag = self.ag_index.get(fingerprint(title + " " + body))
        if ag:
            title, body = (
                model_text(NEWS_TAG.sub(" ", normalize_wire(t))) for t in (title, body)
            )
        body, edits = clean_description(body)
        hard = []
        review = list(edits)
        if reviewed_author_biography(title, body):
            hard.append("已核原始摘要仅含作者履历")
        if TITLE_PLACEHOLDER.fullmatch(title):
            hard.append("题名为明确占位内容")
        elif title.strip(" .:/").casefold() in {"unknown", "untitled"}:
            hard.append("单词题名真实性待核")
        if any(re.search(r"&BAD:[\w#]+;", t, re.IGNORECASE) for t in (title, body)):
            hard.append("HTML实体残留")
        if re.search(
            r"\[(?:(?:text|description|abstract) truncated|truncated|read more)\]\s*$",
            body,
            re.IGNORECASE,
        ):
            hard.append("来源明确标示摘要截断")
        for field, raw, clean in (
            ("Title", raw_title, title),
            ("abstract", raw_body, body),
        ):
            if wire_damage(raw) or re.search(
                r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", raw
            ):
                hard.append(field + "/字符损坏")
            if not norm(clean):
                hard.append(field + "/缺少有效文字")
            confirmed, uncertain = inspect_text(clean)
            # The fresh raw build quarantines uncertain encoding until reviewed.
            hard.extend(field + "/" + rule for rule, _ in confirmed + uncertain)
        findings = text_quality.inspect(title, body) + label_leak.inspect(
            title, body, row.code
        )
        if (raw_title, raw_body) != (title, body):
            # Catalogue headings at a line boundary lose that boundary after rendering.
            findings.extend(label_leak.inspect(raw_title, raw_body, row.code))
        for action, rule, _ in findings:
            if rule in NEWS_RULES:
                review.append(rule)
                continue
            if action == "exclude" or rule in (
                label_leak.CONFLICT_RULE,
                "网页源代码残留",
                "HTML实体残留",
            ):
                hard.append(rule)
            else:
                review.append(rule)
        if "facsimile reprint" in body.casefold() and norm(body) in (
            FACSIMILE,
            "large print edition " + FACSIMILE,
        ):
            hard.append("摘要仅含影印通告")
        if len(body.split()) < 15:
            hard.append("摘要少于15词")
        if not hard:
            body_lang, body_confidence = self.language(body)
            title_lang, title_confidence = self.language(title)
            if body_lang != "__label__en":
                hard.append("摘要未识别为英语")
            if title_lang != "__label__en":
                # Short names and acronyms give the detector too little context.
                # Preserve weak Latin-script calls only with confident English prose.
                words = norm(title).split()
                if (
                    body_lang == "__label__en"
                    and body_confidence >= 0.90
                    and title_confidence < 0.60
                    and 1 <= len(words) <= 3
                    and re.search("[a-zA-Z]", title)
                    and all(
                        not c.isalpha() or "LATIN" in unicodedata.name(c, "")
                        for c in title
                    )
                ):
                    review.append("短题名语言低置信，按英语摘要保留")
                else:
                    hard.append("题名未识别为英语")
        return title, body, ag, sorted(set(hard)), sorted(set(review))
