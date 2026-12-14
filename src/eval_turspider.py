"""Matched before/after evaluation using the published ordered TURSpider EX."""

from collections import Counter
import json
import math
from pathlib import Path
import re
import time

from src.data import build_prompt, load_split
from src.reward import extract_sql
from src.sql_exec import execute_sql, results_match
from src.turspider import official_sql


def score_prediction(example, sql):
    query = official_sql(example["gold_sql"])
    gold = execute_sql(example["db_id"], query, timeout_s=5, max_rows=100_000)
    if not gold.ok:
        raise RuntimeError(f"Strict dev gold execution failed for row {example['row_id']}: {gold.error}")
    predicted = execute_sql(example["db_id"], official_sql(sql, True),
                            timeout_s=5, max_rows=100_000) if sql else None
    valid = predicted is not None and predicted.ok
    exact = bool(valid and predicted.rows == gold.rows)
    aware = bool(valid and results_match(predicted.rows, gold.rows, "order by" in query.lower()))
    return gold, predicted, valid, exact, aware


def generation_settings(tokenizer, max_tokens):
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=max_tokens, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id, disable_compile=True,
    )


def extract_prediction(completion):
    tagged = extract_sql(completion)
    if tagged is not None:
        return tagged, True
    plain = re.sub(r"(?is)^\s*<think>.*?</think>\s*", "", completion).strip()
    plain = re.sub(r"(?is)^```(?:sql|sqlite)?\s*|\s*```$", "", plain).strip()
    return (plain if re.match(r"(?is)^(?:select|with)\b", plain) else None), False


def prediction_error(valid, error, completion, generation_failed=False):
    if generation_failed:
        return "generation_failure"
    if valid:
        return None
    if error == "no_sql":
        return "empty_generation" if not completion.strip() else "malformed_generation"
    message = (error or "").lower()
    if any(piece in message for piece in ("no such table", "no such column", "ambiguous column")):
        return "schema_linking"
    if any(piece in message for piece in ("syntax error", "incomplete input", "unrecognized token", "one statement")):
        return "syntax"
    if "interrupted" in message or "timeout" in message:
        return "timeout"
    return "sqlite_execution"


def execution_record(result):
    if result is None:
        return None

    def cell(value):
        if isinstance(value, bytes):
            return {"sqlite_blob_hex": value.hex()}
        if isinstance(value, float) and not math.isfinite(value):
            return {"sqlite_real": str(value)}
        return value

    return {"ok": result.ok, "columns": result.columns, "error": result.error,
            "rows": [[cell(value) for value in row] for row in result.rows]}


def evaluate(model, tokenizer, output, batch_size, max_tokens, *, examples=None, capture_execution=False):
    import torch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / ("baseline_results.jsonl" if capture_execution else "results.jsonl")
    summary_path = output / ("baseline_metrics.json" if capture_execution else "summary.json")
    if result_path.exists():
        raise FileExistsError(f"An evaluation already exists at {result_path}")
    dev = load_split("dev") if examples is None else examples
    texts = [
        tokenizer.apply_chat_template(build_prompt(row), tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
        for row in dev
    ]
    lengths = [len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts]
    ordinals = sorted(range(len(dev)), key=lambda index: (lengths[index], index))
    all_rows = []
    model.eval()
    generation = generation_settings(tokenizer, max_tokens)
    started = time.monotonic()
    with result_path.open("w", encoding="utf-8") as file:
        for pos in range(0, len(dev), batch_size):
            indices = ordinals[pos:pos + batch_size]
            enc = tokenizer([texts[i] for i in indices], padding=True, add_special_tokens=False,
                            return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            t0 = time.monotonic()
            generation_error = None
            try:
                with torch.inference_mode():
                    generated = model.generate(**enc, generation_config=generation)
                torch.cuda.synchronize()
                new_tokens = generated[:, enc["input_ids"].shape[1]:].tolist()
                if len(new_tokens) != len(indices):
                    raise ValueError("Unexpected number of generated sequences")
            except Exception as exc:
                if not capture_execution:
                    raise
                generation_error = f"{type(exc).__name__}: {exc}"
                print(f"Generation failed for rows {[dev[i]['row_id'] for i in indices]}: {generation_error}", flush=True)
                new_tokens = [[] for _ in indices]
            elapsed = time.monotonic() - t0
            for index, tokens in zip(indices, new_tokens, strict=True):
                ex = dev[index]
                completion = tokenizer.decode(tokens, skip_special_tokens=True)
                if tokenizer.eos_token_id in tokens:
                    actual = tokens[:tokens.index(tokenizer.eos_token_id) + 1]
                else:
                    actual = [token for token in tokens if token != tokenizer.pad_token_id]
                sql, tagged = extract_prediction(completion)
                gold, predicted, valid, exact, aware = score_prediction(ex, sql)
                row = {**ex, "completion": completion, "sql": sql, "tagged": tagged,
                       "valid": valid, "execution_correct": exact, "order_aware_correct": aware,
                       "gold_ok": gold.ok, "gold_error": gold.error,
                       "error": predicted.error if predicted is not None else "no_sql",
                       "prompt_tokens": lengths[index], "generated_tokens": len(actual),
                       "latency_s": elapsed / len(indices)}
                if capture_execution:
                    row.update(batch_latency_s=elapsed, batch_size=len(indices),
                               error_category=prediction_error(valid, row["error"], completion, generation_error is not None),
                               generation_error=generation_error)
                payload = {**row, "gold_execution": execution_record(gold),
                           "predicted_execution": execution_record(predicted)} if capture_execution else row
                file.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
                all_rows.append(row)
            file.flush()
            if pos % (batch_size * 20) == 0:
                print(f"Evaluation {output.name}: {len(all_rows)}/{len(dev)}", flush=True)
    if sorted(row["row_id"] for row in all_rows) != sorted(row["row_id"] for row in dev):
        raise ValueError("Unexpected final dev coverage")
    if any(not row["gold_ok"] for row in all_rows):
        raise ValueError("At least one dev gold query failed during evaluation")
    errors = Counter()
    for row in all_rows:
        if not row["valid"]:
            error = (row["error"] or "").lower()
            group = (
                "no_sql" if error == "no_sql" else "schema_linking"
                if "no such table" in error or "no such column" in error else "syntax"
                if any(word in error for word in ("syntax error", "incomplete input", "unrecognized token"))
                else "sqlite_execution"
            )
            errors[group] += 1
    tiers = {}
    for tier in ("easy", "medium", "hard", "extra"):
        bucket = [row for row in all_rows if row["hardness"] == tier]
        tiers[tier] = {"rows": len(bucket), "correct": sum(row["execution_correct"] for row in bucket)}
    n = len(all_rows)
    summary = {"rows": n, "correct": sum(row["execution_correct"] for row in all_rows),
               "execution_accuracy_pct": sum(row["execution_correct"] for row in all_rows) * 100 / n,
               "order_aware_ex_pct": sum(row["order_aware_correct"] for row in all_rows) * 100 / n,
               "valid_sql_pct": sum(row["valid"] for row in all_rows) * 100 / n,
               "format_pct": sum(row["tagged"] for row in all_rows) * 100 / n,
               "mean_generated_tokens": sum(row["generated_tokens"] for row in all_rows) / n,
               "generation_tokens_per_second": sum(row["generated_tokens"] for row in all_rows)
               / sum(row["latency_s"] for row in all_rows),
               "duration_s": time.monotonic() - started, "errors": dict(errors), "difficulty": tiers}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return summary
