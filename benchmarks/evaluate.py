"""Rerun the published strict dev protocol on the final 4B adapter."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from src.eval_turspider import evaluate, generation_settings
from src.model import ROOT, load_final_model


def turspider(model, tokenizer, output):
    os.environ.setdefault("TURSPIDER_CHECKOUT", str(ROOT / "data/upstream/TURSpider"))
    os.environ.setdefault("TURSPIDER_DATABASES", str(ROOT / "data/turspider_databases"))
    os.environ.setdefault("TURSPIDER_FINAL_DATASET", str(ROOT / "data/turspider_strict_final"))
    return evaluate(model, tokenizer, output, batch_size=1, max_tokens=512)


def birdturk(model, tokenizer, output):
    import torch
    from .birdturk.download import DEV, REVISION
    from .birdturk.grounding import build_grounded_prompt
    from .birdturk.protocol import score

    audit_path = Path(__file__).parent / "birdturk/gold_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    excluded = {row["question_id"] for row in audit["failures"]}
    all_rows = json.loads(DEV.read_text(encoding="utf-8"))
    rows = [row for row in all_rows if row["question_id"] not in excluded]
    assert audit["revision"] == REVISION and len(all_rows) == 1534 and len(rows) == 1530
    generation = generation_settings(tokenizer, 1024)
    counts = Counter()
    difficulty = {tier: Counter() for tier in ("basit", "orta", "zor")}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.jsonl").open("x", encoding="utf-8") as stream:
        for i, row in enumerate(rows, 1):
            prompt = tokenizer.apply_chat_template(build_grounded_prompt(row), tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
            prefix = enc.input_ids.shape[1]
            assert prefix + 1024 <= 5632, row["question_id"]
            with torch.inference_mode():
                ids = model.generate(**enc, generation_config=generation)[0, prefix:].tolist()
            record = score(row, tokenizer.decode(ids, skip_special_tokens=True).strip())
            tally = dict(rows=1, correct=int(record["correct"]), valid=int(record["valid"]))
            counts.update(tally)
            difficulty[row["difficulty"]].update(tally)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if i % 25 == 0 or i == len(rows):
                print(f"BIRDTurk {i}/{len(rows)} | correct={counts['correct']}", flush=True)
    summary = dict(counts, ex_pct=100 * counts["correct"] / len(rows),
                   valid_sql_pct=100 * counts["valid"] / len(rows), difficulty=difficulty)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("turspider", "birdturk"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, tokenizer = load_final_model()
    run = turspider if args.benchmark == "turspider" else birdturk
    print(json.dumps(run(model, tokenizer, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
