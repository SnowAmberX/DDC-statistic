"""Work-family clustering: series/subtitle/edition isolation + boilerplate-free multi-tier near-duplicate detection."""

import hashlib
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from preprocess import LEADING_ARTICLE, norm, principal_title_key, strip_series_suffix

HERE = Path(__file__).resolve().parent

# Multi-tier near-duplicate rules over boilerplate-stripped normalized abstracts:
# - near_4gram_60: >= 8 distinct shared 4-grams AND >= 60% containment of shorter abstract
#   (catches short-abstract editions like 34th/58th ed as well as full paraphrases).
# - near_3gram_50: >= 15 distinct shared 3-grams AND >= 50% containment (applied with
#   same-DDC or title-token guard to prevent cross-DDC publisher template chaining).
# - shared_passage_8gram: >= 15 distinct shared 8-grams (~22+ verbatim words, any length ratio).
NEAR_TIERS = (
    ("near_4gram_60", 4, 8, 3, 5),
    ("near_3gram_50", 3, 15, 1, 2),
    ("shared_passage_8gram", 8, 15, 0, 1),
)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|[\r\n]+")
BOILERPLATE_DOC_FREQ = 12
MAX_SERIES_BUCKET = 24


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, x: int) -> int:
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: int, b: int) -> bool:
        a, b = self.root(a), self.root(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        return True


def find_boilerplate_sentences(
    abstracts: list[str], min_doc_freq: int = BOILERPLATE_DOC_FREQ
) -> set[str]:
    """Identify corpus-wide repeated publisher/series boilerplate sentences (>=8 words)."""
    doc_freq: Counter = Counter()
    for body in abstracts:
        long_sents = {
            s
            for s in (norm(frag) for frag in SENTENCE_SPLIT.split(body))
            if len(s.split()) >= 8
        }
        doc_freq.update(long_sents)
    return {s for s, c in doc_freq.items() if c >= min_doc_freq}


def strip_boilerplate_sentences(
    abstracts: list[str],
    min_doc_freq: int = BOILERPLATE_DOC_FREQ,
    boilerplate: set[str] | None = None,
) -> list[str]:
    """Remove corpus-wide repeated publisher/series boilerplate sentences before n-gram matching."""
    if boilerplate is None:
        boilerplate = find_boilerplate_sentences(abstracts, min_doc_freq=min_doc_freq)
    cleaned = []
    for body in abstracts:
        sents = [norm(s) for s in SENTENCE_SPLIT.split(body) if norm(s)]
        kept = [s for s in sents if len(s.split()) < 8 or s not in boilerplate]
        cleaned.append(" ".join(kept) if kept else " ".join(sents))
    return cleaned


def compile_near_matcher(tmp_dir: Path) -> Path:
    binary = tmp_dir / "near_match"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            str(HERE / "near_match.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


def run_near_pairs(
    norm_abstracts: list[str],
    tiers: tuple[tuple[str, int, int, int, int], ...] = NEAR_TIERS,
) -> dict[str, list[tuple[int, int]]]:
    """Run C++17 n-gram containment matcher across all configured tiers."""
    results: dict[str, list[tuple[int, int]]] = {name: [] for name, *_ in tiers}
    if not norm_abstracts:
        return results
    with tempfile.TemporaryDirectory(prefix="ddc-near-") as tmp:
        tmp_path = Path(tmp)
        binary = compile_near_matcher(tmp_path)
        abs_path = tmp_path / "abstracts.txt"
        with abs_path.open("w", encoding="utf-8") as out:
            for text in norm_abstracts:
                out.write(text + "\n")
        for name, n, min_shared, num, den in tiers:
            edges_path = tmp_path / f"edges_{name}.txt"
            proc = subprocess.run(
                [
                    str(binary),
                    str(abs_path),
                    str(edges_path),
                    str(n),
                    str(min_shared),
                    str(num),
                    str(den),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"near_match failed ({name}): {proc.stderr.strip()}")
            pairs = results[name]
            with edges_path.open("r", encoding="utf-8") as inp:
                for line in inp:
                    a, b = map(int, line.split())
                    pairs.append((a, b))
    return results


def abstract_overlap_signal(
    words_a: list[str],
    words_b: list[str],
    min_jaccard: float = 0.15,
    min_contiguous: int = 8,
) -> bool:
    """Detect whether two abstracts share genuine content overlap."""
    if not words_a or not words_b:
        return False
    set_a, set_b = set(words_a), set(words_b)
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    if union and inter / union >= min_jaccard:
        return True
    if min(len(words_a), len(words_b)) <= 450 and inter >= min_contiguous:
        match = SequenceMatcher(None, words_a, words_b, autojunk=False).find_longest_match()
        if match.size >= min_contiguous:
            return True
    return False


def _title_tokens_close(t_a: str, t_b: str) -> bool:
    if not t_a or not t_b:
        return False
    if t_a == t_b:
        return True
    sa, sb = set(t_a.split()), set(t_b.split())
    if not sa or not sb:
        return False
    return len(sa & sb) / min(len(sa), len(sb)) >= 0.50


def build_families(
    records: list[dict],
    catalogue_records: list[dict] | None = None,
) -> tuple[dict[str, str], set[str], list[dict]]:
    """Cluster works into atomic leak-proof families.

    Returns:
      - family_of: work_id -> deterministic family_id
      - catalogue_linked: set of work_ids linked to any catalogue-verified anchor
      - audit_rows: list of dicts describing every multi-member family and its merge-reason combinations
    """
    catalogue_records = catalogue_records or []
    all_items = []
    for r in records:
        all_items.append(
            {
                "id": r["work_id"],
                "ddc": r["DDC"],
                "title": r["Title"],
                "abstract": r["abstract"],
                "is_catalogue": False,
            }
        )
    for r in catalogue_records:
        all_items.append(
            {
                "id": "CAT:" + r["作品ID"],
                "ddc": r["DDC"],
                "title": r["Title"],
                "abstract": r["description"],
                "is_catalogue": True,
            }
        )

    n = len(all_items)
    uf = UnionFind(n)
    reasons_by_edge: list[tuple[int, int, str]] = []

    def link(a: int, b: int, reason: str) -> None:
        if uf.join(a, b):
            reasons_by_edge.append((a, b, reason))

    norm_titles = [norm(x["title"]) for x in all_items]
    base_titles = [norm(strip_series_suffix(x["title"])) for x in all_items]
    principal_titles = [principal_title_key(x["title"]) for x in all_items]
    raw_norm_abstracts = [norm(x["abstract"]) for x in all_items]
    stripped_abstracts = strip_boilerplate_sentences([x["abstract"] for x in all_items])
    word_lists = [a.split() for a in stripped_abstracts]

    # 1. Exact normalized full title or abstract
    by_full_title: dict[str, int] = {}
    by_exact_abs: dict[str, int] = {}
    for i in range(n):
        if norm_titles[i]:
            first = by_full_title.setdefault(norm_titles[i], i)
            if first != i:
                link(first, i, "exact_title")
        if raw_norm_abstracts[i]:
            first = by_exact_abs.setdefault(raw_norm_abstracts[i], i)
            if first != i:
                link(first, i, "exact_abstract")

    # 2. Balanced parenthetical/edition/volume series-suffix rule
    by_base: dict[str, list[int]] = defaultdict(list)
    for i, bt in enumerate(base_titles):
        if bt and len(bt.split()) >= 2 and len(bt) >= 8:
            by_base[bt].append(i)

    for bt, idxs in by_base.items():
        if len(idxs) < 2 or not any(norm_titles[i] != bt for i in idxs):
            continue
        word_cnt, char_cnt = len(bt.split()), len(bt)
        for pos, i in enumerate(idxs):
            for j in idxs[:pos]:
                if uf.root(i) == uf.root(j) or norm_titles[i] == norm_titles[j]:
                    continue
                one_unq = (norm_titles[i] == bt) != (norm_titles[j] == bt)
                same_ddc = all_items[i]["ddc"] == all_items[j]["ddc"]
                if (
                    (same_ddc and one_unq and word_cnt >= 2 and char_cnt >= 8)
                    or (same_ddc and word_cnt >= 3 and char_cnt >= 12 and len(idxs) <= MAX_SERIES_BUCKET)
                    or (one_unq and word_cnt >= 4 and char_cnt >= 18 and len(idxs) <= MAX_SERIES_BUCKET)
                    or abstract_overlap_signal(word_lists[i], word_lists[j])
                ):
                    link(i, j, "series_suffix")

    # 3. Principal title (colon/semicolon/dash/slash subtitle stripped) rule
    by_principal: dict[str, list[int]] = defaultdict(list)
    for i, pt in enumerate(principal_titles):
        if pt and len(pt.split()) >= 2 and len(pt) >= 8:
            by_principal[pt].append(i)

    for pt, idxs in by_principal.items():
        if len(idxs) < 2:
            continue
        word_cnt, char_cnt = len(pt.split()), len(pt)
        # Always check pairs where at least one title is the bare principal title
        # (stripping leading article consistently with principal_title_key).
        bare_idxs = [
            i
            for i in idxs
            if LEADING_ARTICLE.sub("", norm_titles[i]) == pt
            or LEADING_ARTICLE.sub("", base_titles[i]) == pt
        ]
        if bare_idxs and len(idxs) <= 200:
            for i in bare_idxs:
                for j in idxs:
                    if i == j or uf.root(i) == uf.root(j):
                        continue
                    same_ddc = all_items[i]["ddc"] == all_items[j]["ddc"]
                    if (
                        abstract_overlap_signal(word_lists[i], word_lists[j])
                        or (word_cnt >= 3 and char_cnt >= 14)
                        or (word_cnt == 2 and char_cnt >= 16)
                    ):
                        link(i, j, "principal_title")
        # For two DIFFERENT subtitles sharing a prefix (e.g. series volumes), require
        # strong content overlap so distinct volumes in a series are not over-merged.
        if len(idxs) <= MAX_SERIES_BUCKET:
            for pos, i in enumerate(idxs):
                for j in idxs[:pos]:
                    if uf.root(i) == uf.root(j):
                        continue
                    if abstract_overlap_signal(
                        word_lists[i], word_lists[j], min_jaccard=0.35, min_contiguous=15
                    ):
                        link(i, j, "principal_title")

    # 4. Boilerplate-stripped multi-tier n-gram near-duplicate detection
    near_matches = run_near_pairs(stripped_abstracts)
    for tier_name, pairs in near_matches.items():
        for a, b in pairs:
            if uf.root(a) == uf.root(b):
                continue
            same_ddc = all_items[a]["ddc"] == all_items[b]["ddc"]
            # Guard looser 3-gram tier against cross-DDC publisher template chaining,
            # using full normalized titles so parenthetical topic words (e.g. Minecraft) survive.
            if tier_name == "near_3gram_50" and not same_ddc:
                if not _title_tokens_close(norm_titles[a], norm_titles[b]):
                    continue
            link(a, b, tier_name)

    # Assemble components and deterministic family IDs
    members_by_root: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        members_by_root[uf.root(i)].append(i)

    reasons_by_root: dict[int, set[str]] = defaultdict(set)
    for a, b, reason in reasons_by_edge:
        reasons_by_root[uf.root(a)].add(reason)

    family_of: dict[str, str] = {}
    catalogue_linked: set[str] = set()
    audit_rows: list[dict] = []

    for root, members in sorted(members_by_root.items()):
        has_cat = any(all_items[i]["is_catalogue"] for i in members)
        work_members = [all_items[i] for i in members if not all_items[i]["is_catalogue"]]
        if not work_members:
            continue
        anchor_id = min(m["id"] for m in work_members)
        fid = "F" + hashlib.sha256(anchor_id.encode("utf-8")).hexdigest()[:16]
        for m in work_members:
            family_of[m["id"]] = fid
            if has_cat:
                catalogue_linked.add(m["id"])
        if len(members) > 1:
            reasons = sorted(reasons_by_root[root])
            if has_cat:
                reasons.append("catalogue_linked")
            audit_rows.append(
                {
                    "family_id": fid,
                    "member_count": len(work_members),
                    "catalogue_linked": int(has_cat),
                    "reasons": "|".join(sorted(set(reasons))),
                    "ddcs": "|".join(sorted({m["ddc"] for m in work_members})),
                    "work_ids": "|".join(sorted(m["id"] for m in work_members)),
                    "sample_title": work_members[0]["title"][:120],
                }
            )

    audit_rows.sort(key=lambda r: r["family_id"])
    return family_of, catalogue_linked, audit_rows
