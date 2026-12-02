"""Identify encoding corruption in bibliographic text."""

import re

# Unambiguous byte-decoding damage and visible serialisation artefacts in prose.
RULES = {
    "替代符或异常控制符": r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]",
    "西文误解码": r"(?:Ã|Â)[\u00a0-\u00bf€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ]|â(?:€|¦|\?{1,2}|e(?:\(tm\)|oe|[~\x22]))|ï¿½|ðŸ|Ã[?+](?=[A-Za-z])|(?:Â[ \t]+){3,}|Â(?<=[a-z]Â)(?=[a-z])|ÐÐ(?=[A-Za-z])",
    "中西文误解码": r"鈥(?:檚|檇|旸|昦)|鈥(?<=[a-z]鈥)(?=[a-z])|莽(?<=[A-Za-z]莽)(?=[a-z])|锟斤拷",
    "人名或词内部异常符号": r"©(?<=[A-Za-z]©)[œĐơƯđŁ♭®øʹð¯ı·ÞØ]|[¿](?<=[A-Za-z]¿)(?:s|t|ll|ve|re|d|m)\b",
    "词内异常问号": r"\?(?<=[A-Za-z]\?)(?:s|t|ll|ve|re|d|m)\b(?![=/])",
    "排版空格实体残留": r"(?:&?nbsp;)+",
    "可见转义残留": r"_x000[BDbd]_|\{[uU](?:200[0-9a-fA-F]|201[0-9a-fA-F]|2026)\}|\\u(?:201[89a-fA-F]|00[bB]7)\b|\\u(?:201[cCdD])",
}
STRONG = [(name, re.compile(expr)) for name, expr in RULES.items()]
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
SUSPECT = re.compile(
    r"\?{2,}|\?(?<=[A-Za-z]\?)(?=[a-z])|[ÃÂÐ鈥]|©(?=[^\s0-9])|¿|¬(?=\S)|\\u[0-9A-Fa-f]{4}|\{u[0-9A-Fa-f]{4}\}"
)
FAST = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9fÃÂâïðÐ鈥莽锟©¿?¬_{\\]")


def snippet(s, start, end):
    return (
        s[max(0, start - 20) : min(len(s), end + 24)]
        .replace("\n", " ")
        .replace("\r", " ")
    )


def inspect_text(text):
    if "nbsp;" not in text and not FAST.search(text):
        return [], []
    searchable = URL.sub(lambda m: " " * len(m.group()), text) if "?" in text else text
    confirmed = []
    for reason, pattern in STRONG:
        # URL query syntax can legitimately contain a question mark.
        sample = searchable if reason == "词内异常问号" else text
        if match := pattern.search(sample):
            confirmed.append((reason, snippet(text, *match.span())))
    pending = []
    if not confirmed and (match := SUSPECT.search(searchable)):
        pending.append(("待判别字符", snippet(text, *match.span())))
    return confirmed, pending
