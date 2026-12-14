"""TURSpider's original TSV splits, DDL, and official ordered EX comparator."""

import ast
from contextlib import closing
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
REVISION = "49bb962d60bac1718e33113fb8ca4a7824e53bb2"
EXPECTED_ROWS = {"train": 8659, "dev": 1034}


def checkout():
    return Path(os.environ["TURSPIDER_CHECKOUT"])


def base():
    return Path(os.environ["TURSPIDER_DATABASES"])


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def db_path(db_id):
    db_id = db_id.strip('"')
    if not db_id or db_id in {".", ".."} or any(ch in db_id for ch in "/\\:"):
        raise ValueError(f"Invalid database ID {db_id!r}")
    return base() / db_id / f"{db_id}.sqlite"


def connect(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True, timeout=2)
    db.execute("PRAGMA query_only = ON")
    db.execute("PRAGMA trusted_schema = OFF")
    return db


def load_split(split):
    path = checkout() / "data" / f"{split}.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t", strict=True)
        if reader.fieldnames != ["db_id", "question", "hardness", "query"]:
            raise ValueError(f"Unexpected TURSpider columns in {split}")
        rows = []
        for index, row in enumerate(reader, 1):
            if None in row or any(value is None or not value.strip() for value in row.values()):
                raise ValueError(f"Malformed {split} row {index}")
            rows.append({"row_id": index, "db_id": row["db_id"].strip('"'),
                         "question": row["question"], "gold_sql": row["query"], "hardness": row["hardness"]})
    if len(rows) != EXPECTED_ROWS[split]:
        raise ValueError(f"Unexpected {split} count {len(rows)}")
    return rows


@lru_cache(maxsize=None)
def schema(db_id):
    with closing(connect(db_path(db_id))) as con:
        tables = {
            name for database, name, kind, *_ in con.execute("PRAGMA table_list")
            if database == "main" and kind in {"table", "virtual", "view"} and not name.startswith("sqlite_")
        }
        ddl = [
            sql.rstrip(";") + ";" for name, sql in con.execute(
                "SELECT name, sql FROM sqlite_schema WHERE type IN ('table', 'view') "
                "AND sql IS NOT NULL ORDER BY type, name COLLATE BINARY"
            ) if name in tables
        ]
    if not ddl or len(ddl) != len(tables):
        raise ValueError(f"Incomplete schema for {db_id}")
    return "\n\n".join(ddl)


@lru_cache(maxsize=1)
def template():
    return json.loads((ROOT / "configs/turspider-prompt.json").read_text(encoding="utf-8"))


def build_prompt(row):
    prompt = template()
    return [{"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"].format(
                schema=schema(row["db_id"]), question=row["question"])}]


@lru_cache(maxsize=1)
def official_normalizer():
    # Verified against the pinned evaluator hash before this method is used.
    path = checkout() / "code/evaluation/evaluate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SpiderEvaluator")
    function = next(method for method in cls.body if isinstance(method, ast.FunctionDef)
                    and method.name == "turkish_char_analysis")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["turkish_char_analysis"]


def official_sql(sql, prediction=False):
    trimmed = sql.strip().strip(",.;")
    return official_normalizer()(None, trimmed) if prediction else trimmed


def extract_databases():
    for archive in sorted((checkout() / "database").glob("database_part*.zip")):
        with ZipFile(archive) as zipped:
            for member in zipped.infolist():
                if member.is_dir():
                    continue
                rel = PurePosixPath(member.filename)
                if rel.is_absolute() or ".." in rel.parts or ":" in member.filename or "\\" in member.filename:
                    raise ValueError(f"Unexpected archive path {member.filename!r}")
                out = base().joinpath(*rel.parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.resolve().is_relative_to(base().resolve()):
                    raise ValueError(f"Unexpected archive destination {out}")
                with zipped.open(member) as source, out.open("wb") as target:
                    shutil.copyfileobj(source, target)


def validate(manifest_path, extract=False):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    revision = subprocess.check_output(
        ["git", "-C", str(checkout()), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION or revision != manifest["git_commit"]:
        raise ValueError("Wrong TURSpider revision")
    for name, expected in manifest["upstream_files_sha256"].items():
        if digest(checkout() / name) != expected:
            raise ValueError(f"TURSpider source hash mismatch: {name}")
    if extract:
        extract_databases()
    for name, expected in manifest["extracted_files_sha256"].items():
        if digest(base() / name) != expected:
            raise ValueError(f"TURSpider extracted file hash mismatch: {name}")
    stats = {}
    for split in EXPECTED_ROWS:
        rows = load_split(split)
        missing = {row["db_id"] for row in rows if not db_path(row["db_id"]).is_file()}
        if missing:
            raise ValueError(f"Missing database files: {missing}")
        stats[split] = {
            "rows": len(rows), "unique_questions": len({row["question"] for row in rows}),
            "databases": len({row["db_id"] for row in rows}),
            "distinct_sql": len({row["gold_sql"] for row in rows}),
            "duplicate_rows": len(rows) - len({
                (row["db_id"], row["question"], row["gold_sql"], row["hardness"]) for row in rows
            }),
        }
    return stats
