"""Bounded, question-conditioned grounding from read-only SQLite data."""

from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
import re
import sqlite3
import unicodedata

from .protocol import build_prompt, database


SAMPLE_ROWS = 1024
MAX_RELATIONS = 16
MAX_VALUE_COLUMNS = 8
MAX_VALUES = 3


def terms(text):
    plain = unicodedata.normalize("NFKD", text.casefold().replace("ı", "i"))
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return frozenset(t for t in re.findall(r"[^\W_]+", plain) if len(t) >= 2)


def identifier(name):
    return '"' + name.replace('"', '""') + '"'


@lru_cache
def catalog(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    relations, columns = [], []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("PRAGMA trusted_schema = OFF")
        tables = db.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for table, in tables:
            for _, _, target, source_col, target_col, *_ in db.execute(
                    "SELECT * FROM pragma_foreign_key_list(?) ORDER BY id, seq", (table,)):
                if target_col is not None:
                    relations.append((table, source_col, target, target_col))
            names = [name for name, in db.execute("SELECT name FROM pragma_table_info(?)", (table,))]
            if not names:
                continue
            fields = [identifier(name) for name in names]
            projections = ", ".join(
                f"CASE WHEN typeof({field})='text' AND length({field}) BETWEEN 1 AND 72 "
                f"THEN {field} END" for field in fields
            )
            samples = [Counter() for _ in names]
            for row in db.execute(f"SELECT {projections} FROM {identifier(table)} LIMIT ?", (SAMPLE_ROWS,)):
                for counter, value in zip(samples, row, strict=True):
                    if value and value.isprintable():
                        counter[value] += 1
            for col, counts in zip(names, samples, strict=True):
                if counts:
                    values = [(value, terms(value)) for value, _ in counts.most_common()]
                    columns.append((table, col, terms(table) | terms(col), len(counts), values))
    return relations, columns


def build_grounded_prompt(row):
    query_terms = terms(row["question"] + " " + (row["evidence"] or ""))
    relations, columns = catalog(database(row))
    chosen = []
    for table, col, names, distinct, values in columns:
        overlap = len(names & query_terms)
        hits = [(len(words & query_terms), value) for value, words in values if words & query_terms]
        if hits:
            hits.sort(key=lambda item: -item[0])
            selected = [value for _, value in hits[:MAX_VALUES]]
            priority = (2, hits[0][0], overlap)
        elif distinct <= 12:
            selected = [value for value, _ in values[:MAX_VALUES]]
            priority = (1, overlap, -distinct)
        else:
            continue
        chosen.append((priority, table, col, selected))
    chosen.sort(key=lambda item: item[0], reverse=True)
    ranked_fk = sorted(relations, key=lambda link: -len(terms(" ".join(link)) & query_terms))
    prompt = build_prompt(row)
    sections = []
    if ranked_fk:
        links = [f"{a}.{b} → {c}.{d}" for a, b, c, d in ranked_fk[:MAX_RELATIONS]]
        sections.append("Tanımlı yabancı anahtarlar:\n" + "\n".join(links))
    if chosen:
        examples = [f"{table}.{col}: {json.dumps(values, ensure_ascii=False)}"
                    for _, table, col, values in chosen[:MAX_VALUE_COLUMNS]]
        sections.append("Veritabanından örnek metin değerleri:\n" + "\n".join(examples))
    if sections:
        prompt[1]["content"] += "\n\n" + "\n\n".join(sections)
    return prompt
