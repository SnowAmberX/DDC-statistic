"""Build work components over raw records before sampling, independently of any split.

Input texts are the repaired model inputs. Shallow DDC annotations participate in
linkage but cannot supply a three-digit representative. All indices are positions
in the input sequence, including held-out catalogue works supplied by the caller.
"""

import hashlib
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from cross_overlap import plain, title_close, title_keys
from news_reference import fingerprint
from records import norm
from text_quality import SOURCE, SOURCE_TITLE

# Beyond this many different candidates a title, sentence or short-text anchor
# is too widely shared to establish identity on its own.
COMMON = 32
SENTENCES = re.compile(r"(?<=[.!?。！？])\s+|[\r\n]+")
WIRE_PREFIX = re.compile(
    r"^\s*(?:(?:[\w .,'’/-]{1,75}\s+)?\(" + SOURCE + r"\)|" + SOURCE + r")\s*[-–—]+\s+",
    re.IGNORECASE,
)
CITY_PREFIX = re.compile(r"^[A-Z][A-Z .,'’/-]{2,45}\s+[-–—]+\s+")
CODE = re.compile(r"[0-9]{1,3}")
NOTICE = re.compile(
    r"(?:large print edition )?this book is a facsimile reprint and may contain "
    r"imperfections such as marks notations marginalia and flawed pages"
)
EDITION_SUFFIX = re.compile(r"\s*[\[(]([^()\[\]]{1,100})[\])]\s*[/.,]?\s*$")
ADAPTATION = re.compile(
    r"\b(?:adapted|adaptation|abridged|retold|retelling|illustrated classics?|"
    r"illustrated edition|graphic novel)\b",
    re.IGNORECASE,
)


def canonical(text):
    return norm(text) if text.isascii() else plain(text)


def digest(text):
    return hashlib.sha256(text.encode()).digest()


def sentences(body):
    for fragment in SENTENCES.split(body):
        fragment = canonical(fragment)
        if fragment:
            yield fragment


def matching_sentences(doc, wire):
    body = doc.abstract
    if wire:
        body = WIRE_PREFIX.sub("", body, count=1)
        body = CITY_PREFIX.sub("", body, count=1)
    return sentences(body)


def adaptation_title(title):
    suffix = EDITION_SUFFIX.search(title)
    if suffix and ADAPTATION.search(suffix[1]):
        base = canonical(title[: suffix.start()])
        if len(base.split()) >= 2 and len(base) >= 6:
            return base
    return ""


class Components:
    def __init__(self, documents):
        size = len(documents)
        self.parent = list(range(size))
        self.size = [1] * size
        self.special = bytearray(bool(d.special) for d in documents)

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.special[a] |= self.special[b]
        return True


def five_word_pairs(texts, work):
    """Use near.cpp's exact >=20 distinct shared 5-grams AND >=80% containment."""
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix="raw-near-") as tmp:
        temp = Path(tmp)
        with (temp / "abstracts").open("w", encoding="utf-8") as out:
            for text in texts:
                out.write(text + "\n")
        binary = temp / "near"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                str(Path(__file__).with_name("near.cpp")),
                "-o",
                str(binary),
            ],
            check=True,
        )
        subprocess.run(
            [str(binary), str(temp / "abstracts"), str(temp / "edges")], check=True
        )
        with (temp / "edges").open() as rows:
            for row in rows:
                yield tuple(map(int, row.split()))


def group_documents(documents, work):
    """Return [(source indices, isolation reason)], plus integer audit counts."""
    comp = Components(documents)
    stats = Counter()
    flagged = {}
    titles = [""] * len(documents)
    by_title = defaultdict(list)
    by_abstract = defaultdict(list)
    wire = bytearray(len(documents))
    source_keys = {}
    fingerprints = {}

    def link(a, b, rule):
        if comp.join(a, b):
            stats[rule] += 1

    def mark(i, reason):
        flagged.setdefault(i, reason)

    # Several conservative rules consult links established by earlier evidence.
    # Order by the observed content, with the row address only a final tie-break.
    order = sorted(
        range(len(documents)),
        key=lambda i: (
            documents[i].abstract,
            documents[i].title,
            documents[i].code,
            documents[i].special,
            documents[i].ag_key,
            documents[i].uid,
        ),
    )
    for i in order:
        doc = documents[i]
        if not CODE.fullmatch(doc.code) and not (doc.special and doc.code == ""):
            raise ValueError(f"非法原始 DDC 层级 {doc.uid!r}: {doc.code!r}")
        t, a = canonical(doc.title), canonical(doc.abstract)
        titles[i] = t
        if not t or not a:
            mark(i, "缺题名或摘要")
        if NOTICE.fullmatch(a):
            mark(i, "纯影印通告")
        if t:
            by_title[t].append(i)
        if a:
            # Compact long prose also links editorial spacing variants. For short
            # strings retain word boundaries to avoid e.g. 'now here'/'nowhere'.
            compact = a.replace(" ", "")
            by_abstract[digest(compact if len(compact) >= 55 else a)].append(i)
        wire[i] = bool(
            doc.ag_key
            or WIRE_PREFIX.match(doc.abstract)
            or SOURCE_TITLE.search(doc.title)
        )
        for kind, key in (
            ("来源行相同", doc.uid),
            ("AG原始行相同", doc.ag_key),
            ("专项核验ID相同", doc.special),
        ):
            if key:
                signature = (kind, key)
                link(source_keys.setdefault(signature, i), i, kind)
        signature = fingerprint(doc.title + " " + doc.abstract)
        if signature:
            link(fingerprints.setdefault(signature, i), i, "题名摘要全文指纹相同")
    del source_keys, fingerprints

    unique = []
    aliases = {}
    for group in by_abstract.values():
        first = group[0]
        if len(group) >= COMMON and len({titles[i] for i in group}) >= COMMON:
            for i in group:
                mark(i, "高频共用摘要")
            stats["高频共用摘要桶"] += 1
            continue
        if any(i in flagged for i in group):
            for i in group:
                mark(i, "关联异常摘要")
            continue
        unique.append(first)
        for i in group[1:]:
            link(first, i, "摘要全文相同")
            wire[first] |= wire[i]
        if (
            len(group) > 1
            and not wire[first]
            and len(set(norm(documents[first].abstract).split())) < 8
        ):
            distinct = sorted({titles[i] for i in group})
            if any(
                not title_close(a, b)
                for pos, a in enumerate(distinct)
                for b in distinct[:pos]
            ):
                mark(first, "异题短摘要待核")
    del by_abstract

    # Preserve all raw title variants from strong identity links: a source row,
    # an AG reference, a catalogue anchor, a full fingerprint or an exact
    # abstract. Original punctuation is significant for subtitle/byline keys.
    root_titles = defaultdict(dict)
    for i in order:
        root = comp.root(i)
        if comp.size[root] > 1:
            root_titles[root][documents[i].title] = i
    alias_groups = {
        root: tuple(names.values())
        for root, names in root_titles.items()
        if len(names) > 1
    }
    for i in unique:
        root = comp.root(i)
        if root in alias_groups:
            aliases[i] = alias_groups[root]
    del root_titles, alias_groups

    # Count sentence frequency across *distinct* abstracts, so duplicate source
    # exports do not turn one useful sentence into a corpus-wide template.
    frequency = Counter()
    for i in unique:
        keys = {
            digest(s)
            for s in matching_sentences(documents[i], wire[i])
            if s.count(" ") >= 7
        }
        frequency.update(sorted(keys))
    boilerplate = {key for key, n in frequency.items() if n >= COMMON}
    del frequency
    stats["高频句式数"] = len(boilerplate)
    indices = []
    bodies = []
    news_leads = {}
    for i in unique:
        pieces = list(matching_sentences(documents[i], wire[i]))
        retained = [
            s for s in pieces if s.count(" ") < 7 or digest(s) not in boilerplate
        ]
        if len(pieces) != len(retained):
            stats["移除共用句的唯一摘要数"] += 1
        text = " ".join(retained)
        if not text or (len(retained) != len(pieces) and text.count(" ") < 9):
            mark(i, "高频模板主导")
            continue
        if wire[i] and retained[0] == pieces[0]:
            head = retained[0]
            if head.count(" ") >= 11 and len(set(head.split())) >= 10:
                key = digest(head)
                link(news_leads.setdefault(key, i), i, "新闻首句相同")
        indices.append(i)
        bodies.append(text)
    del unique, boilerplate, news_leads

    # Treat explicitly identified editions as a split family only when their
    # summaries also share a long, distinctive contiguous passage. A shared
    # work title or series name alone is not evidence of an adaptation.
    families = defaultdict(set)
    for j, i in enumerate(indices):
        for alias in aliases.get(i, (i,)):
            base = adaptation_title(documents[alias].title)
            if base:
                families[base].add(j)
    for j, i in enumerate(indices):
        for alias in aliases.get(i, (i,)):
            if titles[alias] in families:
                families[titles[alias]].add(j)
    for bucket in families.values():
        if not 1 < len(bucket) <= COMMON:
            continue
        candidates = sorted(bucket)
        for pos, j in enumerate(candidates):
            for k in candidates[:pos]:
                a, b = indices[j], indices[k]
                if comp.root(a) == comp.root(b):
                    continue
                left, right = bodies[j].split(), bodies[k].split()
                if min(len(left), len(right)) < 12 or max(len(left), len(right)) > 512:
                    continue
                match = SequenceMatcher(
                    None, left, right, autojunk=False
                ).find_longest_match()
                if (
                    match.size >= 12
                    and match.size * 2 >= min(len(left), len(right))
                    and len(set(left[match.a : match.a + match.size])) >= 10
                ):
                    link(a, b, "改编题名且共有长段情节")
    del families

    def related_titles(a, b):
        return any(
            titles[x] == titles[y] or title_close(titles[x], titles[y])
            for x in aliases.get(a, (a,))
            for y in aliases.get(b, (b,))
        )

    def relate(a, b, rule):
        # A high-overlap book passage with dissimilar titles may be publisher
        # boilerplate. Quarantine these works without building chains of titles.
        if (
            wire[a]
            or wire[b]
            or comp.special[comp.root(a)]
            or comp.special[comp.root(b)]
            or related_titles(a, b)
        ):
            link(a, b, rule)
        elif comp.root(a) != comp.root(b):
            mark(a, "异题近似摘要待核")
            mark(b, "异题近似摘要待核")
            stats["异题近似证据对"] += 1

    if any(t.count(" ") >= 23 for t in bodies):
        for a, b in five_word_pairs(bodies, work):
            relate(indices[a], indices[b], "五词片段近重复")

    # A qualifying short abstract must contain its central 8-word anchor. Index
    # just those anchors, and test verbatim token boundaries before linking.
    anchors = defaultdict(list)
    for j, text in enumerate(bodies):
        words = text.split()
        if 10 <= len(words) <= 27 and len(set(words)) >= 8:
            start = (len(words) - 8) // 2
            anchors[" ".join(words[start : start + 8])].append(j)
    # Index the complete short texts in frequent anchor buckets. This caps the
    # lookup work at the number of supported passage lengths per occurrence.
    # Sharing eight words alone is insufficient grounds for exclusion.
    frequent = {}
    for key, bucket in anchors.items():
        if len(bucket) >= COMMON:
            by_length = defaultdict(lambda: defaultdict(list))
            for k in bucket:
                by_length[len(bodies[k].split())][bodies[k]].append(k)
            frequent[key] = by_length
    for j, text in enumerate(bodies):
        words = text.split()
        padded = " " + text + " "
        seen = set()
        for p in range(len(words) - 7):
            key = " ".join(words[p : p + 8])
            bucket = anchors.get(key)
            if not bucket:
                continue
            if key in frequent:
                for length, passages in frequent[key].items():
                    start = p - (length - 8) // 2
                    if start < 0 or start + length > len(words):
                        continue
                    candidates = passages.get(
                        " ".join(words[start : start + length]), ()
                    )
                    if len(candidates) >= COMMON:
                        mark(indices[j], "高频共用短文全文")
                    else:
                        for k in candidates:
                            if k != j and (len(bodies[k]) < len(text) or k < j):
                                relate(indices[k], indices[j], "短摘要逐词包含")
                continue
            if key in seen:
                continue
            seen.add(key)
            for k in bucket:
                if k == j or (len(bodies[k]) == len(text) and j < k):
                    continue
                if " " + bodies[k] + " " in padded:
                    relate(indices[k], indices[j], "短摘要逐词包含")
    del anchors, frequent

    # Match caption/subtitle, agency-suffix, article and catalogue byline
    # variants. Compare distinct representatives only and cap bucket size so a
    # whole series cannot generate a quadratic number of pair comparisons.
    variants = defaultdict(list)
    for j, i in enumerate(indices):
        keys = set()
        for alias in aliases.get(i, (i,)):
            _, variant_keys = title_keys(SOURCE_TITLE.sub("", documents[alias].title))
            keys.update(variant_keys)
        for key in sorted(keys):
            variants[key].append(j)
    for bucket in variants.values():
        if len(bucket) > COMMON:
            stats["高频主标题桶"] += 1
            continue
        for pos, j in enumerate(bucket):
            for k in bucket[:pos]:
                a, b = indices[j], indices[k]
                if comp.root(a) == comp.root(b):
                    continue
                left, right = bodies[j].split(), bodies[k].split()
                shorter, longer = sorted((len(left), len(right)))
                if shorter < 8 or longer > 512 or shorter < 0.60 * longer:
                    continue
                matcher = SequenceMatcher(None, left, right, autojunk=False)
                if matcher.quick_ratio() < 0.73:
                    continue
                ratio = matcher.ratio()
                if ratio < 0.73 or matcher.find_longest_match().size < 8:
                    continue
                if (wire[a] or wire[b] or ratio >= 0.90) and related_titles(a, b):
                    link(a, b, "题名变体且摘要词序相近")
                else:
                    mark(a, "主标题相同且摘要部分重叠")
                    mark(b, "主标题相同且摘要部分重叠")
    del variants

    del bodies, indices

    # An exact title with unconnected texts can be a homonym. Protect the split
    # without converting one ubiquitous title into a bridge between many works.
    # Evaluate all ambiguous titles against the pre-title components first.
    title_edges = []
    for group in by_title.values():
        if len(group) < 2:
            continue
        roots = {comp.root(i) for i in group}
        if len(roots) < 2:
            continue
        for i in group:
            mark(i, "同题独立摘要待核")
        if len(roots) < COMMON:
            title_edges.append(group)
        else:
            stats["高频异文题名桶"] += 1
    for group in title_edges:
        for i in group[1:]:
            link(group[0], i, "精确题名待核")
    del by_title, title_edges

    grouped = defaultdict(list)
    for i in order:
        grouped[comp.root(i)].append(i)
    results = []
    for members in grouped.values():
        codes = {documents[i].code for i in members if documents[i].code}
        deepest = max(codes, key=lambda c: (len(c), c), default="")
        if any(documents[i].special for i in members):
            reason = "专项关联"
        elif any(len({c for c in codes if len(c) == d}) > 1 for d in (1, 2, 3)):
            reason = "同层异码"
        elif any(not deepest.startswith(c) for c in codes):
            reason = "跨层不一致"
        elif any(i in flagged for i in members):
            reason = next(flagged[i] for i in members if i in flagged)
        elif len(deepest) != 3:
            reason = "仅浅层"
        else:
            reason = ""
        results.append((sorted(members), reason))
        stats["组数_" + (reason or "可选代表")] += 1
    stats["输入记录数"] = len(documents)
    stats["作品组数"] = len(results)
    results.sort(key=lambda group: group[0][0])
    return results, dict(sorted(stats.items()))
