"""Repair documented AG News entity spellings in model text after source matching."""

import html
import re

# The news export inserts a space before encoded punctuation and drops the "&".
# Decode only spellings observed in this release. Words like "range;" and "it;"
# are also valid HTML entity names but occur literally in these news articles.
NAMED = r"(?:quot|apos|amp|lt|gt|hellip|rsquo|mdash)"
NUMBER = r"(?:36|37|0?38|39|133|14[5-9]|15[013]|160|163|821[127]|822[01]|[xX]2014)"
APOSTROPHE = r"&?(?:#(?:39|146|8217)|apos|rsquo);"
PROTECTED = r"(?:https?://|www\.)\S+|`[^`\n]*`"
TOKEN = re.compile(
    r"(?P<protected>" + PROTECTED + r")"
    # AG's legacy wire export escapes a currency amount as \$24 in prose.
    r"|(?P<currency>\\{1,2}\$)(?=[0-9])"
    # The four spaced bare opening quotes in the snapshot precede another quote.
    r"|(?P<opening>\A(?:39|147);)(?=[^\W_]|\s+#39;)"
    r"|(?P<contraction>(?<=[A-Za-z])[ \t]+"
    + APOSTROPHE
    + r")(?=(?:s|t|d|m|ll|re|ve)\b)"
    r"|(?P<nested>\bamp;apos;)"
    r"|(?P<amount>\bpound;)(?=\d)"
    r"|(?P<numeric>(?<![\w&#])&?#" + NUMBER + r";)"
    r"|(?P<named>(?<![\w&])&?" + NAMED + r";)"
)
DAMAGE = re.compile(
    r"(?P<protected>" + PROTECTED + r")"
    r"|(?P<bytes>&?#195;\s*&?#169;)"
    r"|(?P<value>\ufffd|&?#(?:[xX][0-9a-fA-F]{1,8}|[0-9]{1,8});)"
)


def normalize_wire(text):
    """For confirmed AG texts, restore known punctuation without decoding URLs."""

    def replace(hit):
        token = hit[0]
        if hit.lastgroup == "protected":
            return token
        if hit.lastgroup == "currency":
            return "$"
        if hit.lastgroup == "opening":
            return html.unescape("&#" + token)
        if hit.lastgroup == "amount":
            return "£"
        if hit.lastgroup == "nested":
            return "'"
        return html.unescape("&" + token.lstrip().lstrip("&"))

    return TOKEN.sub(replace, text)


def wire_damage(text):
    """Identify unrecoverable placeholders and serialized controls outside URLs/code."""
    if "#" not in text and "\ufffd" not in text:
        return False
    for hit in DAMAGE.finditer(text):
        if hit.lastgroup == "protected":
            continue
        if hit.lastgroup == "bytes" or hit[0] == "\ufffd":
            return True
        body = hit[0].lstrip("&#")[:-1]
        cp = int(body[1:], 16) if body.startswith(("x", "X")) else int(body)
        # HTML maps some Windows-1252 control numbers to real punctuation,
        # e.g. 146 is a curly apostrophe and 151 an em dash.
        if (
            cp == 0xFFFD
            or cp < 0x20
            and cp not in (9, 10, 13)
            or cp in (0x7F, 0x81, 0x8D, 0x8F, 0x90, 0x9D)
            or 0xD800 <= cp <= 0xDFFF
            or cp > 0x10FFFF
        ):
            return True
    return False
