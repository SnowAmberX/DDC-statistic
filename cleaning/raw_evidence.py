"""Record source labels separately from fitness for use as classifier input."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

from raw_groups import canonical
from records import norm, reader, writer

AI_EXACT = "与标记AI记录共用摘要"
AI_NEAR = "与标记AI记录五词片段近重复"


def marked_ai_matches(documents, sources, work, result):
    """Return source-ID reasons, with original AI source positions for all matches."""
    fields = (
        "source_id",
        "marked_ai_source_id",
        "reason",
        "shared_5grams",
        "shorter_5grams",
    )
    hits = {}
    with writer(result / "source_ai_matches.csv.gz", fields) as ledger:
        if not sources or not documents:
            return hits
        references = sorted(sources)
        with tempfile.TemporaryDirectory(dir=work, prefix="raw-ai-") as temp:
            root = Path(temp)
            reference_path, candidate_path = root / "ai", root / "candidates"
            with reference_path.open("w", encoding="utf-8") as stream:
                for body in references:
                    stream.write(body + "\n")
            with candidate_path.open("w", encoding="utf-8") as stream:
                for doc in documents:
                    text = canonical(doc.abstract)
                    stream.write(text + "\n")
                    if text in sources:
                        hits[doc.uid] = AI_EXACT
                        for witness in sorted(sources[text]):
                            ledger.writerow(
                                dict(
                                    zip(
                                        fields,
                                        (doc.uid, witness, AI_EXACT, "", ""),
                                        strict=True,
                                    )
                                )
                            )
            binary, pairs = root / "near", root / "pairs"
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
                [
                    str(binary),
                    "--reference",
                    str(reference_path),
                    str(candidate_path),
                    str(pairs),
                ],
                check=True,
            )
            with pairs.open() as records:
                for line in records:
                    candidate, ref, common, shorter = map(int, line.split())
                    doc = documents[candidate]
                    text = references[ref]
                    if (
                        doc.uid in hits
                        and hits[doc.uid] == AI_EXACT
                        and canonical(doc.abstract) == text
                    ):
                        continue  # This exact source pair was already recorded.
                    hits.setdefault(doc.uid, AI_NEAR)
                    for witness in sorted(sources[text]):
                        ledger.writerow(
                            dict(
                                zip(
                                    fields,
                                    (doc.uid, witness, AI_NEAR, common, shorter),
                                    strict=True,
                                )
                            )
                        )
    return hits


def long_abstract_key(rendered):
    normalized = norm(rendered)
    words = normalized.split()
    if len(words) < 40 or len(set(words)) < 30:
        return b""
    return hashlib.sha256(normalized.encode()).digest()


class LabelEvidence:
    def __init__(self):
        self.first_code = {}
        self.conflicts = set()

    def add(self, signature, code):
        if self.first_code.setdefault(signature, code) != code:
            self.conflicts.add(signature)

    def write_conflicts(
        self,
        result,
        filename="source_label_conflicts.csv.gz",
        columns=("raw_text_fingerprint", "model_text_fingerprint"),
    ):
        """Re-read the source ledger so filtered witnesses keep their coordinates."""
        self.first_code.clear()
        conflicts = {signature.hex() for signature in self.conflicts}
        affected = set()
        fields = (
            "fingerprint",
            "source_id",
            "raw_DDC",
            "DDC",
            "eligible_for_grouping",
            "reason",
        )
        with (
            reader(result / "source_rows.csv.gz") as records,
            writer(result / filename, fields) as log,
        ):
            for record in records:
                signatures = {record[column] for column in columns}
                for signature in sorted(signatures & conflicts):
                    if record["eligible_for_grouping"] == "1":
                        affected.add(record["source_id"])
                    if record["label_evidence"] == "1":
                        log.writerow(
                            {
                                "fingerprint": signature,
                                **{f: record[f] for f in fields[1:]},
                            }
                        )
        return affected
