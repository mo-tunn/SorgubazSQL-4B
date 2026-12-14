"""BIRDTurk dev prompts and strict execution scoring."""

from contextlib import closing
from functools import lru_cache
import sqlite3

from src.eval_turspider import extract_prediction
from src.sql_exec import execute_sql

from .download import DATA


SYSTEM = ("Sen bir SQLite uzmanısın. Verilen şema, soru ve ipucunu kullanarak "
          "tek bir SQLite sorgusu yaz. Yalnızca <sql> ve </sql> etiketleri arasına sorguyu yaz.")
USER = "Veritabanı şeması:\n{schema}\n\nSoru:\n{question}\n\nİpucu:\n{evidence}"


def database(row):
    return DATA / "sqlite" / f"{row['db_id']}.sqlite"


@lru_cache
def schema(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        entries = db.execute(
            "SELECT sql FROM sqlite_schema WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    if not entries:
        raise ValueError(f"Missing schema: {path}")
    return "\n\n".join(sql for sql, in entries)


def build_prompt(row):
    return [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=USER.format(schema=schema(database(row)), question=row["question"],
                                             evidence=row["evidence"] or "")),
    ]


def execute(row, sql):
    return execute_sql(row["db_id"], sql, timeout_s=30, max_rows=100_000, database_path=database(row))


def score(row, completion):
    gold = execute(row, row["SQL"])
    if not gold.ok:
        raise RuntimeError(f"Gold SQL failed at question {row['question_id']}: {gold.error}")
    sql, tagged = extract_prediction(completion)
    predicted = execute(row, sql) if sql else None
    valid = bool(predicted and predicted.ok)
    return dict(question_id=row["question_id"], db_id=row["db_id"], difficulty=row["difficulty"],
                sql=sql, tagged=tagged, valid=valid,
                correct=bool(valid and set(predicted.rows) == set(gold.rows)),
                error=predicted.error if predicted else "no_sql")
