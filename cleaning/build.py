"""Rebuild the unpartitioned English DDC corpus from the original Git source tables."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import fasttext
from news_reference import REVISION as NEWS_REVISION
from news_reference import load_index
from raw_catalogue_match import CatalogueWitnessMatcher, load_witnesses
from raw_evidence import (
    AI_EXACT,
    AI_NEAR,
    LabelEvidence,
    long_abstract_key,
    marked_ai_matches,
)
from raw_groups import canonical, group_documents
from raw_identity import content_key
from raw_news_labels import load_news_labels
from raw_paratext import clean_description
from raw_review import load_review
from raw_reviewed_labels import DICTIONARY_REASON, load_reviewed_labels
from raw_sources import REVISION, iter_source_rows
from raw_text import TextCleaner, model_text
from records import reader, writer

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
MODEL = "data/data_merge/lid.176.ftz"
WORK_FIELDS = ("work_id", "source_id", "DDC", "Title", "abstract", "source")
SOURCE_FIELDS = [
    "source_id",
    "path",
    "sheet",
    "record",
    "raw_DDC",
    "cell_type",
    "number_format",
    "DDC",
    "remark",
    "eligible_for_grouping",
    "reason",
    "quality_flags",
    "ag_official_split",
    "ag_row",
    "raw_text_fingerprint",
    "model_text_fingerprint",
    "raw_long_abstract_fingerprint",
    "model_long_abstract_fingerprint",
    "label_evidence",
]


@dataclass(slots=True)
class Document:
    uid: str
    code: str
    title: str
    abstract: str
    ag_key: str = ""
    special: str = ""
    identity: bytes = b""


def sha(path, decoded=False):
    with (
        gzip.open(path, "rb") if decoded and path.suffix == ".gz" else path.open("rb")
    ) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def references(mapping):
    with reader(REFERENCE / "sections.csv") as rows:
        sections = {r["DDC"]: r["label"] for r in rows}
    with reader(mapping) as rows:
        nodes = {(r["Level"], r["Sequence"]) for r in rows}
    return sections, {
        c
        for c in sections
        if all((str(depth), c[:depth].ljust(3, "0")) in nodes for depth in (1, 2, 3))
    }


def collect(repo, revision, workspace, result, mapping):
    catalogue = CatalogueWitnessMatcher(load_witnesses(), revision)
    documents = []
    local_model = workspace / "lid.176.ftz"
    with local_model.open("wb") as stream:
        subprocess.run(
            ["git", "-C", str(repo), "show", revision + ":" + MODEL],
            stdout=stream,
            check=True,
        )
    cleaner = TextCleaner(fasttext.load_model(str(local_model)), load_index())
    news_labels = load_news_labels()
    reviewed_labels = load_reviewed_labels()
    reviewed_ids = set()
    news_conflicts = LabelEvidence()
    sections, supported = references(mapping)
    counts = Counter()
    quality_flags = Counter()
    exclusion_reasons = Counter()
    inventory = []
    ai_sources = defaultdict(list)
    evidence = LabelEvidence()
    by_abstract = LabelEvidence()
    with (
        writer(result / "source_rows.csv.gz", SOURCE_FIELDS) as log,
        writer(
            result / "reviewed_label_sources.csv.gz",
            ["source_id", "raw_text_fingerprint", "DDC", "eligible_for_grouping"],
        ) as reviewed_log,
        writer(
            result / "news_label_provenance.csv.gz",
            [
                "source_id",
                "ag_official_split",
                "ag_row",
                "upstream_DDC",
                "official_topics",
                "historical_observations",
                "historical_column",
                "within_bucket_codes",
                "same_text_conflict",
            ],
        ) as news_log,
        writer(
            result / "review_source_links.csv.gz", ["review_id", "source_id", "match"]
        ) as links,
    ):
        for raw in iter_source_rows(repo, revision, workspace, inventory):
            counts["raw_rows"] += 1
            hit = catalogue.observe(raw)
            if hit is not None:
                links.writerow(
                    {
                        "review_id": hit[0],
                        "source_id": raw.uid,
                        "match": hit[1],
                    }
                )
            if (
                "上游标注AI生成" in raw.error.split("|")
                or raw.remark.strip().casefold() == "ai-generated"
            ):
                rendered = model_text(raw.abstract)
                for ai_body in {
                    canonical(rendered),
                    canonical(clean_description(rendered)[0]),
                } - {""}:
                    ai_sources[ai_body].append(raw.uid)
            reasons = raw.error.split("|") if raw.error else []
            if raw.remark and not reasons:
                reasons.append("来源标记:" + raw.remark)
            if len(raw.code) == 3 and any(
                sections.get(c) in (None, "[Unassigned]")
                for c in (raw.code, raw.code[:2] + "0", raw.code[0] + "00")
            ):
                reasons.append("DDC23未分配")
            raw_key = model_key = b""
            raw_abstract_key = model_abstract_key = b""
            register_label = not reasons and raw.depth == 3
            if not reasons:
                raw_key = content_key(raw.title, raw.abstract)
                rendered_body = model_text(raw.abstract)
                raw_abstract_key = long_abstract_key(rendered_body)
                if register_label:
                    evidence.add(raw_key, raw.code)
                    if raw_abstract_key:
                        by_abstract.add(raw_abstract_key, raw.code)
            ag = None
            soft = []
            if not reasons:
                title, body, ag, hard, soft = cleaner.process(raw)
                reasons.extend(hard)
                if ag or body != rendered_body:
                    # Preserve label evidence on both sides of a text repair.
                    candidate_key = content_key(title, body)
                    if candidate_key != raw_key:
                        model_key = candidate_key
                        if register_label:
                            evidence.add(model_key, raw.code)
                if body != rendered_body:
                    candidate_abstract = long_abstract_key(body)
                    if candidate_abstract and candidate_abstract != raw_abstract_key:
                        model_abstract_key = candidate_abstract
                        if register_label:
                            by_abstract.add(candidate_abstract, raw.code)
                if ag:
                    provenance = news_labels[tuple(ag)]
                    kind = provenance.conflict_kind(raw.title, raw.abstract)
                    news_log.writerow(
                        {
                            "source_id": raw.uid,
                            "ag_official_split": ag[0],
                            "ag_row": ag[1],
                            "upstream_DDC": raw.code,
                            "official_topics": "|".join(provenance.official_topics),
                            "historical_observations": "|".join(
                                ":".join(map(str, ob))
                                for ob in provenance.historical_observations
                            ),
                            "historical_column": "DDC_Level2"
                            if provenance.historical_observations
                            else "",
                            "within_bucket_codes": "|".join(
                                provenance.historical_codes
                            ),
                            "same_text_conflict": kind,
                        }
                    )
                    if kind:
                        news_conflicts.conflicts.update(
                            k for k in (raw_key, model_key) if k
                        )
                if not reasons:
                    ag_key = ":".join(ag) if ag else ""
                    documents.append(
                        Document(
                            raw.uid, raw.code, title, body, ag_key, identity=raw_key
                        )
                    )
            if register_label and (raw_key, raw.code) in reviewed_labels:
                reviewed_log.writerow(
                    {
                        "source_id": raw.uid,
                        "raw_text_fingerprint": raw_key.hex(),
                        "DDC": raw.code,
                        "eligible_for_grouping": int(not reasons),
                    }
                )
                counts["source_rows_with_reviewed_dictionary_label"] += 1
                if not reasons:
                    reviewed_ids.add(raw.uid)
            counts[
                "quarantined_before_grouping" if reasons else "group_input_rows"
            ] += 1
            quality_flags.update(set(soft))
            exclusion_reasons.update(set(reasons))
            log.writerow(
                dict(
                    zip(
                        SOURCE_FIELDS,
                        [
                            raw.uid,
                            raw.path,
                            raw.sheet,
                            raw.row,
                            raw.raw_code,
                            raw.code_type,
                            raw.number_format,
                            raw.code,
                            raw.remark,
                            int(not reasons),
                            "|".join(reasons),
                            "|".join(soft),
                            *(ag or ("", "")),
                            raw_key.hex(),
                            model_key.hex(),
                            raw_abstract_key.hex(),
                            model_abstract_key.hex(),
                            int(register_label),
                        ],
                        strict=True,
                    )
                )
            )
    catalogue.verify(inventory)
    identities = load_review(result / "catalogue_verified.csv", catalogue.resolved)
    anchor_docs = [
        Document(f"review/{key}/{i}", code, t, body, special=key)
        for key, code, _, body, aliases in identities
        for i, t in enumerate(aliases)
    ]
    if counts["raw_rows"] != sum(r["rows"] for r in inventory if r["status"] == "已读"):
        raise ValueError("Raw ledger does not reconcile with per-source input counts")
    write_json(result / "source_inventory.json", inventory)
    by_text_ids = evidence.write_conflicts(result)
    by_abstract_ids = by_abstract.write_conflicts(
        result,
        "source_abstract_conflicts.csv.gz",
        ("raw_long_abstract_fingerprint", "model_long_abstract_fingerprint"),
    )
    affected = dict.fromkeys(by_abstract_ids, "完整长摘要跨原始三级码")
    affected.update(dict.fromkeys(by_text_ids, "原始来源同题同文异码"))
    news_ids = news_conflicts.write_conflicts(result, "source_news_conflicts.csv.gz")
    affected.update(dict.fromkeys(news_ids, "同一新闻的历史来源编码冲突"))
    affected.update(dict.fromkeys(reviewed_ids, DICTIONARY_REASON))
    counts["group_input_rows_with_reviewed_dictionary_label"] = len(reviewed_ids)
    counts["group_input_rows_with_historical_news_conflict"] = len(news_ids)
    counts["conflicting_long_abstract_fingerprints"] = len(by_abstract.conflicts)
    counts["group_input_rows_with_long_abstract_conflict"] = len(by_abstract_ids)
    ai_matches = marked_ai_matches(documents, ai_sources, workspace, result)
    counts["group_input_rows_with_ai_evidence"] = dict(Counter(ai_matches.values()))
    counts["source_conflicting_text_signatures"] = len(evidence.conflicts)
    counts["group_input_rows_with_conflict_evidence"] = len(by_text_ids)
    counts["source_rows_per_quality_flag"] = dict(quality_flags)
    counts["source_rows_per_exclusion_reason"] = dict(exclusion_reasons)
    return (
        anchor_docs + documents,
        len(anchor_docs),
        ai_matches,
        counts,
        supported,
        affected,
    )


def group_reason(original, initial, held, evidence, ai_matches, documents):
    if initial or held:
        return initial or held
    reasons = [
        evidence[documents[i].uid] for i in original if documents[i].uid in evidence
    ]
    if reasons:
        return min(reasons)
    ai = {ai_matches.get(documents[i].uid) for i in original}
    return AI_EXACT if AI_EXACT in ai else AI_NEAR if AI_NEAR in ai else ""


def export_works(documents, anchors, ai_matches, supported, work, result, evidence):
    groups, group_checks = group_documents(documents, work)
    with reader(REFERENCE / "work_id_aliases.csv.gz") as table:
        aliases = {bytes.fromhex(r["anchor_sha256"]): r["work_id"] for r in table}
    with reader(REFERENCE / "unresolved_groups.csv") as table:
        holds = {bytes.fromhex(r["anchor_sha256"]): r["reason"] for r in table}
    seen, seen_holds = set(), set()
    counts, by_code, by_source = Counter(), Counter(), Counter()
    accounted = 0
    fields = ("source_id", "work_id", "DDC", "decision", "reason", "representative")
    with (
        writer(result / "works.csv.gz", WORK_FIELDS) as works,
        writer(result / "group_members.csv.gz", fields) as ledger,
    ):
        for members, initial in groups:
            original = [i for i in members if i >= anchors]
            if not original:
                continue
            anchor = min(documents[i].identity for i in original)
            wid = aliases.get(anchor, "W2" + anchor.hex())
            if wid in seen:
                raise ValueError(f"Duplicate work identity: {wid}")
            seen.add(wid)
            if anchor in holds:
                seen_holds.add(anchor)
            reason = group_reason(
                original, initial, holds.get(anchor), evidence, ai_matches, documents
            )
            rep = None
            if not reason:
                rep = min(
                    (i for i in original if len(documents[i].code) == 3),
                    key=lambda i: (
                        not documents[i].ag_key,
                        documents[i].identity,
                        documents[i].title,
                        documents[i].abstract,
                        documents[i].ag_key,
                        documents[i].uid,
                    ),
                )
                doc = documents[rep]
                if doc.code not in supported:
                    reason, rep = "评测标签映射缺失", None
                else:
                    source = "AG News" if doc.ag_key else "other"
                    by_code[doc.code] += 1
                    by_source[source] += 1
                    works.writerow(
                        dict(
                            zip(
                                WORK_FIELDS,
                                (
                                    wid,
                                    doc.uid,
                                    doc.code,
                                    doc.title,
                                    doc.abstract,
                                    source,
                                ),
                                strict=True,
                            )
                        )
                    )
            counts[reason or "eligible"] += 1
            for i in original:
                doc = documents[i]
                ledger.writerow(
                    dict(
                        zip(
                            fields,
                            (
                                doc.uid,
                                wid,
                                doc.code,
                                "quarantine" if reason else "eligible",
                                reason,
                                int(i == rep),
                            ),
                            strict=True,
                        )
                    )
                )
            accounted += len(original)
    if seen_holds != holds.keys() or accounted != len(documents) - anchors:
        raise ValueError("Unreconciled work grouping or unresolved identity holds")
    with (
        reader(REFERENCE / "sections.csv") as sections,
        writer(result / "per_class.csv", ("DDC", "label", "works")) as out,
    ):
        for row in sections:
            out.writerow(
                {"DDC": row["DDC"], "label": row["label"], "works": by_code[row["DDC"]]}
            )
    return {
        "works": sum(by_code.values()),
        "represented_classes": len(by_code),
        "works_by_source": dict(by_source),
        "group_outcomes": dict(counts),
        "group_checks": group_checks,
    }


def build(repo, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    revision = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", REVISION + "^{commit}"],
        text=True,
    ).strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ddc-clean-", dir=output.parent) as tmp:
        work = Path(tmp)
        result = work / "result"
        result.mkdir()
        docs, anchors, ai, counts, supported, evidence = collect(
            repo, revision, work, result, REFERENCE / "label_mapping.csv"
        )
        print(
            f"Read {counts['raw_rows']:,} source rows; grouping {counts['group_input_rows']:,} rows.",
            flush=True,
        )
        summary = dict(counts)
        summary.update(
            export_works(docs, anchors, ai, supported, work, result, evidence)
        )
        with reader(result / "catalogue_verified.csv") as rows:
            summary["catalogue_verified"] = sum(1 for _ in rows)
        write_json(result / "summary.json", summary)
        manifest = {
            "pipeline": "ddc-clean-v3.1",
            "upstream": "https://github.com/Jerry-poor/DDC-statistic",
            "commit": revision,
            "source_tree": "data/data_merge",
            "ag_news_revision": NEWS_REVISION,
            "runtime": {
                "python": platform.python_version(),
                **{k: version(k) for k in ("openpyxl", "numpy", "fasttext")},
            },
            "reference_sha256": {
                p.name: sha(p) for p in sorted(REFERENCE.iterdir()) if p.is_file()
            },
            "code_sha256": {
                p.name: sha(p)
                for p in sorted(HERE.iterdir())
                if p.suffix in {".py", ".cpp"} and p.name != "verify.py"
            },
            "output_content_sha256": {
                p.name: sha(p, decoded=True) for p in sorted(result.iterdir())
            },
        }
        write_json(result / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        os.rename(result, output)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--upstream",
        type=Path,
        default=HERE.parent,
        help="Git clone holding the pinned source commit",
    )
    cli.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for the complete clean snapshot",
    )
    args = cli.parse_args()
    summary = build(args.upstream, args.output)
    print(
        f"{summary['works']:,} ordinary works; {summary['catalogue_verified']} catalogue-verified records"
    )
