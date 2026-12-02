"""Read the upstream import tables directly from an immutable Git tree."""

import csv
import re
import subprocess
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

REVISION = "84ac373ef48816e66566b35133cb40251373031f"
TABLES = "data/data_merge/"
BATCH = re.compile(r"book_d(?:e|i)scriptions_all([0-9]*)\.csv$", re.IGNORECASE)
RANGE_BOOKS = {
    "0-49.xlsx",
    "053to99.xlsx",
    "104to169.xlsx",
    "104to169_2.xlsx",
    "213-298.xlsx",
    "308 - 396.xlsx",
    "403to474.xlsx",
    "476to603.xlsx",
    "605-765.xlsx",
    "766-909.xlsx",
    "910-940.xlsx",
    "941-970.xlsx",
    "971-999.xlsx",
}
LEVEL_BOOKS = {
    "Lib_Dataset_Level1_30Nov25_final.xlsx": 1,
    "Lib_Dataset_Level2_27Nov25_final.xlsx": 2,
    "Lib_Dataset_Level3_26Nov25_final.xlsx": 3,
}
ALIASES = {
    "code": ("ddc", "ddc-l1", "ddc-l2", "ddc-l3", "mds_code"),
    "title": ("title",),
    "abstract": ("description", "abstract", "desc"),
    "remark": ("remark",),
    "ai_flag": ("ai_generated", "ai-generated", "ai generated"),
}


@dataclass(frozen=True, slots=True)
class RawRow:
    uid: str
    path: str
    sheet: str
    row: int
    code: str
    title: str
    abstract: str
    remark: str
    error: str
    raw_code: str
    depth: int | None
    code_type: str
    number_format: str


def _tree(repo, revision):
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        text=True,
    ).strip()
    listing = subprocess.check_output([*git, "ls-tree", "-rz", commit, "--", "data"])
    for entry in listing.split(b"\0"):
        if entry:
            metadata, pathname = entry.split(b"\t", 1)
            _, kind, blob = metadata.decode("ascii").split(" ")
            yield commit, kind, blob, pathname.decode("utf-8")


def _role(path):
    name = Path(path).name
    if not path.startswith(TABLES):
        return "上游合并派生表" if name.startswith("merged_") else "非原始输入"
    if name in LEVEL_BOOKS:
        return "分层导入工作簿"
    if name in RANGE_BOOKS:
        return "分号段导入工作簿"
    if BATCH.fullmatch(name):
        return "分批导入CSV"
    if name.endswith(".py"):
        return "上游处理脚本"
    if name.endswith(".ftz"):
        return "语言识别模型"
    return "未识别的输入文件"


def _columns(headers, name):
    positions = {}
    errors = []
    normalized = [v.strip().casefold() for v in headers]
    for field, aliases in ALIASES.items():
        hits = [i for i, value in enumerate(normalized) if value in aliases]
        if len(hits) == 1:
            positions[field] = hits[0]
        elif hits:
            errors.append("表头重复映射:" + field)
        elif field not in {"remark", "ai_flag"}:
            errors.append("缺少表头:" + field)
    code_header = normalized[positions["code"]] if "code" in positions else ""
    expected = LEVEL_BOOKS.get(name)
    if expected and code_header != f"ddc-l{expected}":
        errors.append("层级文件与DDC表头不符")
    if not expected and code_header.startswith("ddc-l"):
        errors.append("意外的层级表头")
    return positions, errors


def _ddc(raw, kind, fmt, name, batch):
    if kind not in {"csv", "s", "inlineStr", "n"} or not re.fullmatch(
        r"[0-9]{1,3}", raw
    ):
        return "", None, "DDC缺失或非法"
    level = LEVEL_BOOKS.get(name, 3)
    if batch in (80, 81, 82, 83) and len(raw) < 3:
        return "", None, "第80–83批短码层级不明"
    # Only an explicit three-position display mask can supply missing zeros.
    displayed = raw.zfill(3) if kind == "n" and fmt == "000" else raw
    if level < 3:
        if len(displayed) == level and (kind != "n" or fmt == "0" * level):
            return displayed, level, ""
        if len(displayed) == 3 and displayed[level:] == "0" * (3 - level):
            return displayed[:level], level, ""
        return "", None, "浅层DDC值与声明层级不符"
    if len(displayed) != 3:
        return "", None, "短码缺少明确三位原值或显示格式"
    return displayed, 3, ""


def _table(records, entry, sheet, csv_table):
    name = Path(entry["path"]).name
    batch_match = BATCH.fullmatch(name)
    batch = int(batch_match[1] or "1") if batch_match else None
    headers = [
        str(
            getattr(cell, "value", cell)
            if getattr(cell, "value", cell) is not None
            else ""
        )
        for cell in next(records, ())
    ]
    positions, schema_errors = _columns(headers, name)
    meta = {
        "name": sheet,
        "headers": headers,
        "mapping": {f: headers[i] for f, i in positions.items()},
        "schema_errors": schema_errors,
        "rows": 0,
        "eligible": 0,
        "ai_marked": 0,
        "ddc_types": Counter(),
        "ddc_number_formats": Counter(),
        "raw_code_widths": Counter(),
        "eligible_depths": Counter(),
        "errors": Counter(),
    }
    entry["sheets"].append(meta)
    for number, cells in enumerate(records, 2):
        errors = list(schema_errors)
        fields = {}
        kind, fmt = "", ""
        if len(cells) != len(headers):
            errors.append("记录列数与表头不符")
        for field, column in positions.items():
            cell = cells[column] if column < len(cells) else None
            value = getattr(cell, "value", cell)
            fields[field] = "" if value is None else str(value)
            cell_type = "csv" if csv_table else getattr(cell, "data_type", "missing")
            if field == "code":
                kind = cell_type
                fmt = getattr(cell, "number_format", "") or ""
            elif field == "ai_flag" and cell_type not in {"e", "f"}:
                # XLSX can encode this provenance field as a boolean or 0/1.
                continue
            elif value is not None and (
                not isinstance(value, str) or cell_type in {"e", "f"}
            ):
                errors.append("非文本或错误单元格:" + field)

        raw = fields.get("code", "")
        code, depth, error = _ddc(raw.strip(), kind, fmt, name, batch)
        if error:
            errors.append(error)
        for field in ("title", "abstract"):
            if not fields.get(field, "").strip():
                errors.append("缺少字段值:" + field)
        remark = fields.get("remark", "")
        ai_flag = fields.get("ai_flag", "").strip().casefold()
        if ai_flag not in {"", "true", "false", "yes", "no", "1", "0"}:
            errors.append("未识别的AI来源标记")
        if remark.strip().casefold() == "ai-generated" or ai_flag in {
            "true",
            "yes",
            "1",
        }:
            errors.append("上游标注AI生成")
            meta["ai_marked"] += 1
        elif remark.strip():
            errors.append("未识别的remark")
        meta["rows"] += 1
        meta["ddc_types"][kind] += 1
        if not csv_table:
            meta["ddc_number_formats"][fmt] += 1
        meta["raw_code_widths"][
            str(len(raw.strip()))
            if raw.strip().isascii() and raw.strip().isdigit()
            else "invalid"
        ] += 1
        meta["errors"].update(errors)
        if not errors:
            meta["eligible"] += 1
            meta["eligible_depths"][str(depth)] += 1
        yield RawRow(
            f"{entry['path']}#{sheet}#{number}",
            entry["path"],
            sheet,
            number,
            code,
            fields.get("title", ""),
            fields.get("abstract", ""),
            remark,
            "|".join(errors),
            raw,
            depth,
            kind,
            fmt,
        )


def iter_source_rows(repo: Path, revision: str, work: Path, inventory: list):
    """Yield each logical table record, including quarantines; fill inventory as read.

    CSV record numbers start at two after the header even with multiline records.
    Workbook coordinates use the native sheet name and one-based Excel row. CSV
    decoder and workbook/parser failures stop the run; an incomplete table must
    never be mistaken for a successfully processed branch.
    """
    work.mkdir(parents=True, exist_ok=True)
    seen = {}
    for commit, kind, blob, path in _tree(repo, revision):
        role = _role(path)
        entry = {
            "path": path,
            "blob": blob,
            "commit": commit,
            "role": role,
            "sheets": [],
            "rows": None,
            "eligible": None,
            "status": "跳过",
            "encoding": None,
        }
        inventory.append(entry)
        if kind != "blob":
            raise ValueError(f"Unsupported Git tree type: {kind} {path}")
        if role == "未识别的输入文件":
            raise ValueError(f"Unmapped upstream file: {path}")
        if role not in {"分层导入工作簿", "分号段导入工作簿", "分批导入CSV"}:
            continue
        name = Path(path).name
        batch = BATCH.fullmatch(name)
        ambiguous = bool(batch and batch[1] in {"80", "81", "82", "83"})
        identity = (blob, role, LEVEL_BOOKS.get(name), ambiguous)
        if identity in seen:
            entry["role"] = "与已处理原始文件逐字节重复"
            entry["duplicate_of"] = seen[identity]["path"]
            entry["rows"] = seen[identity]["rows"]
            entry["eligible"] = 0
            continue
        seen[identity] = entry
        with tempfile.TemporaryDirectory(dir=work) as scratch:
            local = Path(scratch) / Path(path).name
            with local.open("wb") as stream:
                subprocess.run(
                    ["git", "-C", str(repo), "cat-file", "blob", blob],
                    stdout=stream,
                    check=True,
                )
            try:
                if local.suffix.lower() == ".csv":
                    with local.open("rb") as raw:
                        bom = raw.read(3) == b"\xef\xbb\xbf"
                    entry["encoding"] = "UTF-8 with BOM" if bom else "UTF-8"
                    with local.open(encoding="utf-8-sig", newline="") as source:
                        yield from _table(
                            csv.reader(source, strict=True), entry, "", True
                        )
                else:
                    entry["encoding"] = "Office Open XML"
                    with closing(
                        load_workbook(local, read_only=True, data_only=False)
                    ) as wb:
                        for sh in wb:
                            yield from _table(iter(sh), entry, sh.title, False)
            except Exception as error:
                entry["status"] = "解析失败"
                entry["failure"] = str(error)
                raise ValueError(
                    f"Cannot read upstream source {path}: {error}"
                ) from error
        entry["status"] = "已读"
        entry["rows"] = sum(s["rows"] for s in entry["sheets"])
        entry["eligible"] = sum(s["eligible"] for s in entry["sheets"])
