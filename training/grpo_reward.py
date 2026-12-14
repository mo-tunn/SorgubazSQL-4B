"""Strict execution reward with bounded credit for partially matching result rows."""
from collections import Counter
from functools import lru_cache

from src.eval_turspider import extract_prediction
from src.reward import completion_text
from src.sql_exec import execute_sql
from src.turspider import official_sql


@lru_cache(maxsize=256)
def gold_result(db, sql):
    result = execute_sql(db, official_sql(sql), timeout_s=5, max_rows=100_000)
    if not result.ok:
        raise RuntimeError(f"Gold failed on {db}: {result.error}")
    return result


def result_reward(actual, expected):
    if actual.rows == expected.rows:
        return 1.0
    if not actual.rows or not expected.rows or len(actual.columns) != len(expected.columns):
        return 0.0
    overlap = sum((Counter(actual.rows) & Counter(expected.rows)).values())
    return 0.20 * (2 * overlap / (len(actual.rows) + len(expected.rows)))


def score(db, gold, completion):
    text = completion_text(completion)
    sql, tagged = extract_prediction(text)
    if not sql:
        return 0.0
    result = execute_sql(db, official_sql(sql, prediction=True), timeout_s=5, max_rows=100_000)
    if not result.ok:
        return 0.0
    return 0.05 + 0.02 * tagged + result_reward(result, gold_result(db, gold))


def targeted_reward(prompts, completions, db_id, gold_sql, **kwargs):
    return [score(db, gold, output) for output, db, gold in zip(completions, db_id, gold_sql, strict=True)]
