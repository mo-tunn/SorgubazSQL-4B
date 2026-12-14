"""Measure Qwen3.5-4B NF4 before and after a fresh two-T4 SFT epoch."""

import argparse
import json
import math
import os
from pathlib import Path


def run(stage, output, *, adapter=None, plan_path=None, shard=None, arm=None, bird_plan=None):
    from unsloth import FastLanguageModel
    from unsloth.models._utils import _model_forced_float32
    import torch
    import psutil
    import yaml
    from datasets import Dataset
    from peft import PeftModel, get_peft_model_state_dict
    from transformers import AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback, TrainingArguments
    from src.data import build_prompt, load_split
    from src.eval_turspider import evaluate
    from src.sql_exec import EVALUATOR_POLICY
    from src.train_turspider import verify_nf4
    from src.turspider import digest

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def write(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    cfg = yaml.safe_load(Path("configs/turspider-qwen35-4b-t4-qlora.yaml").read_text(encoding="utf-8"))
    data_root = Path(cfg["dataset_dir"])
    dataset_manifest = data_root / "dataset_manifest.json"
    assert digest(dataset_manifest) == cfg["expected_manifest_sha256"]
    for name, expected in read(dataset_manifest)["file_sha256"].items():
        assert digest(data_root / name) == expected, name
    prompt_hash = digest(Path("configs/turspider-prompt.json"))
    assert prompt_hash == "7a3c81ea3ff0b1a2a4e76050b69d720929684301f9216dd0ae457ae36125f126"
    assert EVALUATOR_POLICY == "sqlite-dqs-dml-off-v1"
    assert (cfg["model"], cfg["revision"]) == ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    assert world == torch.cuda.device_count() == (2 if stage == "train" and arm is None else 1)
    assert all("T4" in torch.cuda.get_device_name(i) for i in range(world))
    torch.cuda.set_device(rank)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    context = 5632
    encoded = []
    train_rows = load_split("train") if stage == "train" and bird_plan is None else []
    assert len(train_rows) == (8604 if stage == "train" and bird_plan is None else 0)
    assert len(train_rows) == len({row["row_id"] for row in train_rows})
    targets = {}
    bird = read(bird_plan) if bird_plan is not None else None
    if bird is not None:
        assert bird["checkpoint_step"] in (631, 2151) and bird["epochs"] == 1
        for name, expected in bird["adapter_sha256"].items():
            assert digest(adapter / name) == expected, name
        assert {r["db_id"] for r in bird["records"]}.isdisjoint(bird["held_out_databases"])
        cfg["learning_rate"] = bird["learning_rate"]
    if arm is not None:
        from src.eval_turspider import score_prediction

        plan = read(plan_path)
        assert digest(data_root / "train.json") == plan["train_sha256"]
        for name, expected in plan["adapter_sha256"].items():
            assert digest(adapter / name) == expected, name
        by_id = {row["row_id"]: row for row in train_rows}
        train_rows = [by_id[item["row_id"]] for item in plan["records"]]
        assert len(train_rows) == len({row["row_id"] for row in train_rows})
        excluded = set(plan["holdout_databases"])
        for row, item in zip(train_rows, plan["records"], strict=True):
            assert row["db_id"] == item["db_id"] and row["db_id"] not in excluded
            if "teacher_sql" in item:
                assert score_prediction(row, item["teacher_sql"])[3], row["row_id"]
                if arm == "sonnet":
                    targets[row["row_id"]] = item["teacher_sql"]
    examples = ((build_prompt(r), f"<sql>{targets.get(r['row_id'], r['gold_sql'])}</sql>", r["row_id"])
                for r in train_rows) if bird is None else (
                    (r["messages"], r["target"], r["id"]) for r in bird["records"])
    for messages, target_text, row_id in examples:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(target_text, add_special_tokens=False)
        target.append(tokenizer.eos_token_id)
        if not prefix or len(target) < 2 or len(prefix) + len(target) > context:
            raise ValueError(f"Training example exceeds the context or tokenization contract: {row_id}")
        encoded.append({"input_ids": prefix + target, "labels": [-100] * len(prefix) + target})
    model, _ = FastLanguageModel.from_pretrained(
        model_name=cfg["model"], revision=cfg["revision"], use_exact_model_name=True,
        max_seq_length=context, dtype=torch.float16, load_in_4bit=True,
        fast_inference=False, full_finetuning=False, attn_implementation=cfg["attention_implementation"],
        device_map={"": rank},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16),
    )
    quantized = verify_nf4(model)
    assert _model_forced_float32(model)
    assert not getattr(model, "peft_config", None), "Expected original base weights"
    if stage != "train":
        if stage == "dev":
            model = PeftModel.from_pretrained(model, output / "final_lora", is_trainable=False)
        examples = None
        eval_dir = output / stage
        if stage == "collect":
            plan = read(plan_path)
            assert digest(data_root / "train.json") == plan["train_sha256"]
            for name, expected in plan["adapter_sha256"].items():
                assert digest(adapter / name) == expected, name
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            rows = {row["row_id"]: row for row in load_split("train")}
            records = plan["records"][shard::2]
            assert len(records) == 1000
            examples = [rows[record["row_id"]] for record in records]
            assert all(row["db_id"] == record["db_id"] and row["split"] == "train"
                       for row, record in zip(examples, records, strict=True))
            eval_dir = output / f"shard-{shard}"
        model.config.use_cache = True
        metrics = evaluate(model, tokenizer, eval_dir, 1, 512, examples=examples)
        assert metrics["rows"] == (1000 if stage == "collect" else 1034)
        if stage == "dev" and plan_path is not None:
            plan = read(plan_path)
            assert digest(data_root / "train.json") == plan["train_sha256"]
            rows = {row["row_id"]: row for row in load_split("train")}
            holdout = [rows[item["row_id"]] for item in plan["holdout_records"]]
            assert len(holdout) == len({r["row_id"] for r in holdout}) == 400
            assert {row["db_id"] for row in holdout} == set(plan["holdout_databases"])
            evaluate(model, tokenizer, output / "holdout", 1, 512, examples=holdout)
        return

    data = Dataset.from_list(encoded)
    longest = max(encoded, key=lambda item: len(item["input_ids"]))
    print(f"Rank {rank}: {len(data)} train rows, max {len(longest['input_ids'])} tokens.", flush=True)
    if arm is None and bird is None:
        model = FastLanguageModel.get_peft_model(
            model, r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
            target_modules=cfg["target_modules"], use_gradient_checkpointing="unsloth", random_state=3407,
        )
    else:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    initial = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(model).items()}
    lora_b = [tensor for key, tensor in initial.items() if ".lora_B." in key]
    assert lora_b
    if arm is None and bird is None:
        assert all(torch.count_nonzero(tensor).item() == 0 for tensor in lora_b)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name and p.is_floating_point() for name, p in trainable)
    model.enable_input_require_grads()
    model.config.use_cache = False

    def collate(batch):
        assert len(batch) == 1
        item = batch[0]
        tokens = torch.tensor([item["input_ids"]], dtype=torch.long)
        return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens),
                "labels": torch.tensor([item["labels"]], dtype=torch.long)}

    class CheckFinite(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for name in ("loss", "grad_norm"):
                if name in (logs or {}) and not math.isfinite(float(logs[name])):
                    raise RuntimeError(f"SFT step {state.global_step} has non-finite {name}")

    def answer_loss(model, inputs, return_outputs=False):
        tokens = inputs["input_ids"]
        labels = inputs["labels"][0]
        labels = labels[labels != -100]
        outputs = model(input_ids=tokens, attention_mask=inputs["attention_mask"],
                        use_cache=False, logits_to_keep=len(labels) + 1)
        logits = outputs.logits
        assert logits.shape[1] == len(labels) + 1
        loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), labels)
        return (loss, outputs) if return_outputs else loss

    class AnswerTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return answer_loss(model, inputs, return_outputs=return_outputs)

    def encode_holdout(row):
        prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        target = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        assert len(prefix) + len(target) <= context
        return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    with torch.random.fork_rng(devices=[rank]):
        probe = {name: value.to(device=f"cuda:{rank}") for name, value in collate([longest]).items()}
        loss = answer_loss(model, probe)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in trainable)
        del loss, probe
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    print(f"Rank {rank} longest-example backward passed. "
          f"Peak CUDA reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB. "
          f"Available host RAM: {psutil.virtual_memory().available / 2**30:.2f} GiB.", flush=True)

    accumulation = cfg["grad_accum"] // world
    assert accumulation * world == cfg["grad_accum"]
    assert len(data) % cfg["grad_accum"] == 0
    steps = len(data) // cfg["grad_accum"]
    warmup = math.ceil(steps * cfg["warmup_fraction"])
    output.mkdir(exist_ok=True)
    if rank == 0:
        write(output / "sft_config.json", {
            "initial_checkpoint": str(adapter) if arm or bird else None,
            "adapter_initialization": f"GRPO step {bird['checkpoint_step']}" if bird else "existing 4B SFT" if arm else "fresh LoRA",
            "arm": arm, "context_tokens": context, "teacher_targets_used": len(targets),
            "model": cfg["model"], "revision": cfg["revision"], "nf4": quantized, "fp32_safety_path": True,
            "dataset_manifest_sha256": digest(dataset_manifest), "prompt_sha256": prompt_hash,
            "epoch": 1, "train_rows": len(data), "dev_rows_for_training": 0, "seed": cfg["seed"],
            "learning_rate": cfg["learning_rate"], "gradient_accumulation": accumulation,
            "world_size": world, "effective_batch_size": world * accumulation,
            "batch_size": 1, "loss": "assistant SQL and EOS only", "new_optimizer": "adamw_8bit",
            **({"bird_plan_sha256": digest(bird_plan), "holdout_rows": len(bird["holdout"])} if bird else {}),
        })
    holdout = Dataset.from_list([encode_holdout(r) for r in bird["holdout"]]) if bird else None
    if bird and bird["dataset"] == "TURSpider + BIRDTurk":
        holdout = {source: Dataset.from_list([encode_holdout(r) for r in bird["holdout"] if r["source"] == source])
                   for source in ("turspider", "birdturk")}
    trainer = AnswerTrainer(
        model=model, train_dataset=data, eval_dataset=holdout, data_collator=collate, callbacks=[CheckFinite()],
        args=TrainingArguments(
            output_dir=str(output / "checkpoints"), num_train_epochs=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=accumulation, learning_rate=cfg["learning_rate"],
            lr_scheduler_type="cosine", warmup_steps=warmup, optim="adamw_8bit",
            adam_beta1=cfg["adam_beta1"], adam_beta2=cfg["adam_beta2"], weight_decay=cfg["weight_decay"],
            max_grad_norm=cfg["max_grad_norm"], gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, fp16=False, bf16=False,
            seed=cfg["seed"], data_seed=cfg["seed"], logging_steps=1, logging_nan_inf_filter=False,
            save_steps=min(250, steps), save_total_limit=4, report_to="none", remove_unused_columns=False,
            ddp_find_unused_parameters=False, ddp_broadcast_buffers=False,
            per_device_eval_batch_size=1, prediction_loss_only=True, eval_on_start=bird is not None,
        ),
    )
    trainer.model_accepts_loss_kwargs = False
    print(f"Starting {arm or (bird['dataset'] if bird else 'base')} SFT: {len(data)} examples, {steps} updates.", flush=True)
    outcome = trainer.train()
    assert trainer.state.global_step == steps and math.isclose(trainer.state.epoch, 1.0)
    if bird:
        outcome.metrics.update(trainer.evaluate(metric_key_prefix="holdout_after"))
    write(output / f"rank-{rank}-memory.json", {
        "rank": rank, "global_step": trainer.state.global_step,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "host_ram_available_bytes": psutil.virtual_memory().available,
    })
    trainer.accelerator.wait_for_everyone()
    if rank != 0:
        return
    after = get_peft_model_state_dict(model)
    changed = sum(not torch.equal(after[k].detach().cpu(), tensor.to(after[k].dtype))
                  for k, tensor in initial.items())
    assert changed > 0
    final = output / "final_lora"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    trainer.state.save_to_json(str(output / "trainer_state.json"))
    write(output / "training_summary.json", {
        **outcome.metrics, "global_step": trainer.state.global_step, "epoch": trainer.state.epoch,
        "train_rows": len(data), "changed_adapter_tensors": changed,
        "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
    })
    files = {f.relative_to(final).as_posix(): digest(f) for f in sorted(final.rglob("*")) if f.is_file()}
    write(output / "final_adapter_manifest.json", {"files": files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("base", "train", "dev", "collect"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--arm", choices=("gold", "sonnet"))
    parser.add_argument("--bird-plan", type=Path)
    args = parser.parse_args()
    if args.stage == "collect" and (args.adapter is None or args.plan is None or args.shard is None):
        parser.error("collect requires --adapter, --plan and --shard")
    if args.arm is not None and (args.stage != "train" or args.adapter is None or args.plan is None):
        parser.error("--arm requires train, --adapter and --plan")
    if args.bird_plan is not None and (args.stage != "train" or args.adapter is None or args.arm is not None):
        parser.error("--bird-plan requires train and --adapter")
    run(args.stage, args.output, adapter=args.adapter, plan_path=args.plan, shard=args.shard,
        arm=args.arm, bird_plan=args.bird_plan)
