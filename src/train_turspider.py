"""Single-turn Unsloth/TRL GRPO adapted from src.train for one complete TURSpider pass."""

import argparse
from collections import Counter
from functools import wraps
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

from src.data import build_prompt, load_split
from src.eval_turspider import evaluate
from src.reward import MATCH_SCORE, completion_text, execution_reward, format_reward, length_penalty
from src.sql_exec import EVALUATOR_POLICY
from src.turspider import digest, validate


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def dataset_rows(tokenizer):
    train = load_split("train")
    prompts = [{**row, "prompt": build_prompt(row)} for row in train]
    all_chats = [row["prompt"] for row in prompts] + [build_prompt(row) for row in load_split("dev")]
    lengths = []
    for i in range(0, len(all_chats), 64):
        chats = all_chats[i:i + 64]
        encoded = tokenizer.apply_chat_template(chats, add_generation_prompt=True, tokenize=True,
                                                return_dict=True, enable_thinking=False)
        lengths.extend(len(tokens) for tokens in encoded["input_ids"])
    return prompts, max(lengths[:len(train)]), max(lengths[len(train):])


def telemetry(path, stop):
    with path.open("w", encoding="utf-8") as file:
        while not stop.is_set():
            try:
                query = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                     "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=10, check=False,
                )
                record = {"gpu": query.stdout.splitlines(), "returncode": query.returncode}
            except subprocess.TimeoutExpired:
                record = {"gpu": [], "error": "nvidia-smi timeout"}
            file.write(json.dumps({"unix_time": time.time(), **record}) + "\n")
            file.flush()
            stop.wait(10)


def traced_execution(path, group_size, accelerator=None):
    def reward(prompts, completions, db_id, gold_sql, row_id, **kwargs):
        scores = execution_reward(prompts, completions, db_id, gold_sql, **kwargs)
        formats = format_reward(prompts, completions)
        penalties = length_penalty(prompts, completions)
        if len(scores) % group_size:
            raise RuntimeError("TRL returned an incomplete generation group")
        lengths = kwargs.get("completion_ids")
        trainer_state = kwargs.get("trainer_state")
        records = []
        for i in range(0, len(scores), group_size):
            group = slice(i, i + group_size)
            ids = row_id[group]
            if len(set(ids)) != 1:
                raise RuntimeError(f"TRL mixed TURSpider IDs in one generation group: {ids}")
            matches = [MATCH_SCORE if score >= 1.0 else 0 for score in scores[group]]
            validities = [score - match for score, match in zip(scores[group], matches, strict=True)]
            totals = [e + f + p for e, f, p in zip(scores[group], formats[group], penalties[group], strict=True)]
            records.append({
                "row_id": int(ids[0]),
                "global_step_before_update": trainer_state.global_step if trainer_state is not None else None,
                "execution_rewards": matches, "validity_rewards": validities,
                "format_rewards": formats[group], "length_penalties": penalties[group], "total_rewards": totals,
                "variance": statistics.pvariance(totals), "zero_advantage_group": len(set(totals)) == 1,
                "completion_tokens": [len(seq) for seq in lengths[group]] if lengths is not None else None,
                "completion_chars": [len(completion_text(c)) for c in completions[group]],
            })
        if accelerator is not None and accelerator.num_processes > 1:
            from accelerate.utils import gather_object
            records = gather_object(records)
        if accelerator is None or accelerator.is_main_process:
            with path.open("a", encoding="utf-8") as out:
                for record in records:
                    out.write(json.dumps(record) + "\n")
        return scores
    reward.__name__ = "execution_reward"
    return reward


def restore_progress(resume, output):
    old_config = json.loads((resume / "training_config.json").read_text(encoding="utf-8"))
    new_config = json.loads((output / "training_config.json").read_text(encoding="utf-8"))
    fields = ("model", "revision", "context_tokens", "seed", "training_rows", "prompt_sha256", "mode",
              "requested_precision", "num_generations", "batch_size", "grad_accum", "lora_rank",
              "lora_alpha", "lora_dropout", "target_modules", "quantization", "quantization_config",
              "dataset_manifest_sha256", "dataset_file_hashes", "evaluator_policy",
              "quantized_parameters", "unsloth_force_float32")
    if any(old_config.get(key) != new_config.get(key) for key in fields + (
        "target_steps", "sampler_row_ids_sha256", "warmup_steps", "reward_sha256", "world_size",
    )):
        raise ValueError("The previous session used a different model, context, dataset size, prompt or mode")
    target = new_config.get("target_steps", new_config["training_rows"])
    summary_path = resume / "training_summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous["completed_steps"] >= target:
            raise ValueError("Training already reached its target")

    lines = (resume / "reward_history.jsonl").read_text(encoding="utf-8").splitlines()
    valid_lines = []
    seen = set()
    for line in lines:
        try:
            row_id = json.loads(line)["row_id"]
        except (ValueError, KeyError, TypeError):
            break
        if row_id in seen:
            break
        seen.add(row_id)
        valid_lines.append(line)

    size = new_config.get("world_size", 1)
    rng_states = ("rng_state.pth",) if size == 1 else tuple(f"rng_state_{rank}.pth" for rank in range(size))
    states = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", *rng_states)
    checkpoints = sorted(
        (path for path in (resume / "checkpoints").glob("checkpoint-*") if path.name[11:].isdigit()),
        key=lambda path: int(path.name[11:]), reverse=True,
    )
    for checkpoint in checkpoints:
        step = int(checkpoint.name[11:])
        groups_for_step = new_config.get("prompt_groups_per_update", 1)
        if not (0 < step < target and step * groups_for_step <= len(valid_lines)):
            continue
        if new_config.get("quantization") == "nf4":
            try:
                seal = json.loads((checkpoint / "checkpoint_manifest.json").read_text(encoding="utf-8"))
                files = seal["files"]
                required = (*states, "adapter_config.json", "training_config.json",
                            "tokenizer/tokenizer_config.json")
                if (seal["global_step"] != step or not all(name in files for name in required)
                        or any(digest(checkpoint / name) != value for name, value in files.items())):
                    continue
            except (OSError, ValueError, KeyError):
                continue
        if not all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size for name in states):
            continue
        try:
            state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        except ValueError:
            continue
        if state.get("global_step") == step:
            break
    else:
        raise FileNotFoundError(f"No complete resumable checkpoint with a matching reward trace under {resume}")

    for stage in ("before", "after"):
        source = resume / stage
        if (source / "summary.json").exists():
            import shutil
            shutil.copytree(source, output / stage, dirs_exist_ok=True)
    (output / "reward_history.jsonl").write_text(
        "\n".join(valid_lines[:step * groups_for_step]) + "\n", encoding="utf-8"
    )
    return checkpoint


def verify_nf4(model):
    from bitsandbytes.nn import Linear4bit, Params4bit

    modules = [module for module in model.modules() if isinstance(module, Linear4bit)]
    if not modules or not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected materialized bitsandbytes Linear4bit weights")
    dtypes = Counter()
    compute_dtypes = Counter()
    for module in modules:
        weight = module.weight
        state = weight.quant_state
        if (not isinstance(weight, Params4bit) or not weight.bnb_quantized
                or weight.is_floating_point() or weight.requires_grad or weight.device.type != "cuda"
                or state is None or state.quant_type != "nf4"
                or not state.nested or state.state2 is None):
            raise RuntimeError("Expected frozen CUDA NF4 weights with a nested quantization state")
        dtypes[str(weight.dtype)] += 1
        compute_dtypes[str(module.compute_dtype)] += 1
    return {
        "linear4bit_modules": len(modules),
        "storage_dtypes": dict(dtypes),
        "initial_kernel_compute_dtypes": dict(compute_dtypes),
        "packed_weight_bytes": sum(m.weight.numel() * m.weight.element_size() for m in modules),
        "quantized_logical_elements": sum(math.prod(m.weight.quant_state.shape) for m in modules),
    }


def run(args):
    # Set notebook-level restrictions before importing Unsloth/TRL.
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback, BitsAndBytesConfig
    from trl import GRPOConfig, GRPOTrainer
    import torch
    import yaml

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    qlora = cfg.get("quantization") == "nf4"
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    primary = int(os.environ.get("RANK", "0")) == 0
    if world_size != 1 and not (world_size == 2 and qlora and args.mode in {"smoke", "train"}):
        raise RuntimeError("The two-GPU profile is enabled for T4 QLoRA training")
    if not torch.cuda.is_available() or torch.cuda.device_count() != world_size:
        raise RuntimeError(f"Expected {world_size} visible CUDA devices")
    torch.cuda.set_device(local_rank)
    device_name = torch.cuda.get_device_name(local_rank)
    if qlora:
        if "T4" not in device_name:
            raise RuntimeError(f"The QLoRA profile requires a Tesla T4, found {device_name}")
    elif "L40S" not in device_name or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Modal profile requires one BF16-capable NVIDIA L40S")
    if primary:
        print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
    if qlora and args.mode == "train" and not args.approve_full_training:
        raise RuntimeError("Full T4 training requires explicit approval after smoke validation")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    dataset_file_hashes = {}
    dataset_manifest_sha256 = None
    if qlora:
        dataset_dir = (ROOT / cfg["dataset_dir"]).resolve()
        os.environ["TURSPIDER_FINAL_DATASET"] = str(dataset_dir)
        if not os.environ.get("TURSPIDER_CHECKOUT") or not os.environ.get("TURSPIDER_DATABASES"):
            raise RuntimeError("T4 mode requires the pinned TURSpider checkout and extracted database directory")
        manifest_path = dataset_dir / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != "turspider_strict_final":
            raise RuntimeError("The QLoRA profile requires turspider_strict_final")
        if digest(manifest_path) != cfg["expected_manifest_sha256"]:
            raise RuntimeError("Strict final dataset manifest hash mismatch")
        for filename, expected_hash in manifest["file_sha256"].items():
            if digest(dataset_dir / filename) != expected_hash:
                raise RuntimeError(f"Strict final dataset hash mismatch: {filename}")
            dataset_file_hashes[filename] = expected_hash
        dataset_manifest_sha256 = digest(manifest_path)
        dataset_audit = {split: {"rows": len(load_split(split))} for split in ("train", "dev")}
        if (dataset_audit["train"]["rows"] != cfg["expected_train_rows"] or
                dataset_audit["dev"]["rows"] != cfg["expected_dev_rows"]):
            raise RuntimeError(f"Unexpected strict final dataset counts: {dataset_audit}")
        if primary:
            write_json(output / "dataset_manifest.json", manifest)
    dataset_validation = validate(ROOT / "configs/turspider-manifest.json")
    if primary:
        write_json(output / "dataset_audit.json", dataset_validation)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"], padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train, longest_train, longest_dev = dataset_rows(tokenizer)
    context = math.ceil((max(longest_train, longest_dev) + cfg["max_completion_tokens"] + 32) / 256) * 256
    effective_config = {
        **cfg, "training_rows": len(train), "longest_train_prompt": longest_train,
        "longest_dev_prompt": longest_dev, "context_tokens": context,
        "requested_precision": cfg["training_precision"] if qlora else "bf16", "device_name": device_name,
        "device_vram_bytes": torch.cuda.get_device_properties(local_rank).total_memory,
        "world_size": world_size,
        "prompt_sha256": digest(ROOT / "configs/turspider-prompt.json"),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_file_hashes": dataset_file_hashes,
        "expected_optimizer_updates_for_one_epoch": math.ceil(len(train) / (cfg["batch_size"] * cfg["grad_accum"])),
        "mode": args.mode, "evaluator_policy": EVALUATOR_POLICY,
    }
    if primary:
        write_json(output / "training_config.json", effective_config)
    budget_start = time.monotonic()
    quantization = {"quantization_config": BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=cfg["quantization"],
        bnb_4bit_use_double_quant=cfg["double_quant"], bnb_4bit_compute_dtype=torch.float16,
    )} if qlora else {}
    if world_size > 1:
        quantization["device_map"] = {"": local_rank}
    model, _ = FastLanguageModel.from_pretrained(
        model_name=cfg["model"], revision=cfg["revision"], use_exact_model_name=True,
        max_seq_length=context, dtype=torch.float16 if qlora else torch.bfloat16,
        load_in_4bit=bool(cfg.get("load_in_4bit", False)),
        fast_inference=False, full_finetuning=False,
        attn_implementation=cfg.get("attention_implementation", "sdpa"),
        **quantization,
    )
    config_dtypes = Counter(str(p.dtype) for p in model.parameters())
    effective_config["loaded_parameter_tensor_dtypes"] = dict(config_dtypes)
    if qlora:
        from unsloth.models._utils import _model_forced_float32

        quant_config = getattr(model, "quantization_config", None) or getattr(model.config, "quantization_config", None)
        if hasattr(quant_config, "to_dict"):
            quant_config = quant_config.to_dict()
        if not isinstance(quant_config, dict):
            raise RuntimeError("Could not verify the model's bitsandbytes quantization configuration")
        if (quant_config.get("bnb_4bit_quant_type") != "nf4" or
                not quant_config.get("bnb_4bit_use_double_quant") or
                str(quant_config.get("bnb_4bit_compute_dtype", "")).lower() not in {"torch.float16", "float16"}):
            raise RuntimeError(f"Loaded quantization does not match NF4/double-quant/FP16: {quant_config}")
        effective_config["quantization_config"] = quant_config
        effective_config["quantized_parameters"] = verify_nf4(model)
        effective_config["unsloth_force_float32"] = bool(_model_forced_float32(model))
        if not effective_config["unsloth_force_float32"]:
            raise RuntimeError("Unsloth did not enable the Qwen3.5 FP32 safety path")
    elif torch.bfloat16 not in {p.dtype for p in model.parameters()}:
        raise RuntimeError(f"BF16 checkpoint is not loaded: {config_dtypes}")
    if primary:
        write_json(output / "training_config.json", effective_config)
    print(f"Loaded {cfg['model']} with parameter dtypes {dict(config_dtypes)}", flush=True)
    if qlora:
        print(f"NF4 tensor audit: {effective_config['quantized_parameters']}", flush=True)
    if args.mode == "baseline":
        if qlora and args.resume:
            previous = json.loads((args.resume / "training_config.json").read_text(encoding="utf-8"))
            fields = ("model", "revision", "dataset_manifest_sha256", "prompt_sha256",
                      "requested_precision", "unsloth_force_float32", "quantization_config",
                      "quantized_parameters", "baseline_batch_size", "max_completion_tokens")
            if any(previous.get(key) != effective_config[key] for key in fields):
                raise RuntimeError("Baseline and smoke precision or evaluation settings differ")
        evaluate(model, tokenizer, output / "before", cfg["baseline_batch_size"], cfg["max_completion_tokens"])
        write_json(output / "training_summary.json", {"mode": "baseline", "completed_steps": 0})
        return
    if args.mode == "validate":
        if args.resume is None:
            raise ValueError("validate requires a checkpoint path")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume)
        evaluate(model, tokenizer, output / "validation", cfg["baseline_batch_size"], cfg["max_completion_tokens"])
        return
    if args.mode == "post":
        if args.resume is None:
            raise ValueError("post needs a completed training output")
        previous = json.loads((args.resume / "training_summary.json").read_text(encoding="utf-8"))
        if previous["completed_steps"] != previous.get("target_steps"):
            raise ValueError("Post-training evaluation requires a full training pass")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume / "final_lora")
        effective_config["loaded_parameter_tensor_dtypes"] = dict(config_dtypes)
        write_json(output / "training_config.json", effective_config)
        after = evaluate(model, tokenizer, output / "after", cfg["baseline_batch_size"], cfg["max_completion_tokens"])
        before = json.loads((args.resume / "before/summary.json").read_text(encoding="utf-8"))
        write_json(output / "comparison.json", {"before": before, "after": after,
                   "delta_pp": after["execution_accuracy_pct"] - before["execution_accuracy_pct"]})
        return
    checkpoint = None
    if args.resume:
        previous = json.loads((args.resume / "training_config.json").read_text(encoding="utf-8"))
        if previous.get("mode") == "baseline":
            import shutil
            matched_fields = ("model", "revision", "context_tokens", "baseline_batch_size",
                              "max_completion_tokens", "prompt_sha256", "requested_precision", "evaluator_policy")
            if qlora:
                matched_fields += ("dataset_manifest_sha256", "quantization_config",
                                   "quantized_parameters", "unsloth_force_float32")
            if any(previous[key] != effective_config[key] for key in matched_fields):
                raise ValueError("The mounted pre-training evaluation used a different inference configuration")
            if primary:
                shutil.copytree(args.resume / "before", output / "before")
    if args.mode == "train" and not (output / "before/summary.json").is_file() and not (
        args.resume and (args.resume / "before/summary.json").is_file()
    ):
        if world_size > 1:
            raise RuntimeError("Supply the completed matched baseline before distributed training")
        evaluate(model, tokenizer, output / "before", cfg["baseline_batch_size"], cfg["max_completion_tokens"])
        gc.collect()
        torch.cuda.empty_cache()
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        use_gradient_checkpointing="unsloth", random_state=3407,
    )
    if qlora:
        trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or any("lora_" not in name or not p.is_floating_point() for name, p in trainable):
            raise RuntimeError("QLoRA must train LoRA parameters only")
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RuntimeError("QLoRA base model is not marked as 4-bit loaded")
        effective_config["trainable_parameter_tensors"] = len(trainable)
        effective_config["trainable_parameter_count"] = sum(parameter.numel() for _, parameter in trainable)
        effective_config["trainable_parameter_names_sample"] = [name for name, _ in trainable[:12]]
    model.config.use_cache = False
    dataset = Dataset.from_list(train).shuffle(seed=cfg["seed"])
    steps = cfg["expected_optimizer_updates"] if qlora else (
        args.smoke_steps if args.mode == "smoke" else len(train)
    )
    segment_end = args.smoke_steps if args.mode == "smoke" else steps
    segment_budget_seconds = args.segment_seconds or cfg["session_budget_seconds"]
    groups_per_update = cfg["batch_size"] * cfg["grad_accum"] if qlora else 1
    warmup_steps = math.ceil(steps * cfg["warmup_fraction"]) if qlora else (
        0 if args.mode == "smoke" else math.ceil(steps / 10)
    )
    args_grpo = GRPOConfig(
        output_dir=str(output / "checkpoints"), max_steps=-1 if qlora else steps,
        num_train_epochs=cfg.get("num_train_epochs", 1),
        learning_rate=cfg["learning_rate"], adam_beta1=cfg.get("adam_beta1", 0.9),
        adam_beta2=cfg.get("adam_beta2", 0.99), weight_decay=cfg.get("weight_decay", 0.1),
        warmup_steps=warmup_steps,
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"), optim=cfg.get("optimizer", "adamw_8bit"),
        max_grad_norm=cfg["max_grad_norm"], per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_tokens"], num_iterations=cfg.get("num_iterations", 1),
        shuffle_dataset=False, seed=cfg["seed"], data_seed=cfg["seed"],
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        fp16=False, bf16=not qlora, use_vllm=False, beta=0.0,
        save_steps=segment_end if args.mode == "smoke" else cfg["save_steps"],
        save_total_limit=cfg.get("save_total_limit", 2),
        save_only_model=False, logging_steps=1, report_to="none", remove_unused_columns=False,
        logging_nan_inf_filter=not qlora,
        chat_template_kwargs={"enable_thinking": False}, temperature=cfg.get("temperature", 1.0),
        top_p=cfg.get("top_p", 1.0),
        ignore_data_skip=False, dataloader_num_workers=0,
    )

    class PromptBatchGRPOTrainer(GRPOTrainer):
        def get_train_dataloader(self):
            # The public batch size counts prompts. Each prompt contributes a full
            # group of completions to its micro-step. Stock TRL slices this batch
            # into steps_per_generation pieces and keeps the shared token count.
            return self._get_dataloader(
                dataset=self.train_dataset, description="Training",
                batch_size=self.args.generation_batch_size // self.accelerator.num_processes,
                sampler_fn=self._get_train_sampler, is_training=True,
            )

    class SessionLimit(TrainerCallback):
        def __init__(self):
            self.step_times = []
            self.skipped_optimizer_steps = []

        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if args_mode == "smoke":
                torch.cuda.synchronize()
            self.step_times.append(time.monotonic() - self.started)
            if trainer.accelerator.optimizer_step_was_skipped:
                self.skipped_optimizer_steps.append(state.global_step)
            if args_mode == "smoke" and state.global_step >= segment_end:
                control.should_save = True
                control.should_training_stop = True
            if world_size > 1:
                stop = torch.tensor(primary and time.monotonic() - budget_start >= segment_budget_seconds,
                                    dtype=torch.uint8, device=trainer.accelerator.device)
                torch.distributed.broadcast(stop, src=0)
                budget_expired = bool(stop.item())
            else:
                budget_expired = time.monotonic() - budget_start >= segment_budget_seconds
            if budget_expired:
                control.should_save = True
                control.should_training_stop = True
            if qlora and state.global_step >= state.max_steps:
                control.should_save = True
            return control

    class CheckpointSeal(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if not qlora:
                volume_name = os.environ.get("TURSPIDER_MODAL_RESULTS_VOLUME")
                if volume_name:
                    import modal
                    modal.Volume.from_name(volume_name).commit()
                return control
            trainer.accelerator.wait_for_everyone()
            if not trainer.accelerator.is_main_process:
                return control
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
            (checkpoint_dir / "training_config.json").write_text(
                json.dumps(effective_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            files = {
                path.relative_to(checkpoint_dir).as_posix(): digest(path)
                for path in checkpoint_dir.rglob("*") if path.is_file()
            }
            seal = {"global_step": state.global_step, "files": files}
            temp_path = checkpoint_dir / "checkpoint_manifest.tmp"
            temp_path.write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
            temp_path.replace(checkpoint_dir / "checkpoint_manifest.json")
            volume_name = os.environ.get("TURSPIDER_MODAL_RESULTS_VOLUME")
            if volume_name:
                import modal
                modal.Volume.from_name(volume_name).commit()
            return control

    generate = model.generate
    rollout_times = []

    @wraps(generate)
    def timed_generate(*args, **kwargs):
        if args_mode == "smoke":
            torch.cuda.synchronize()
        started = time.monotonic()
        if qlora and kwargs["input_ids"].shape[0] > cfg["num_generations"]:
            # Score all groups together, but hold one group's KV cache at a time.
            size = kwargs["input_ids"].shape[0]
            if args or not all(size == value.shape[0] for value in kwargs.values()
                               if isinstance(value, torch.Tensor)):
                raise RuntimeError("Unexpected batched generation inputs")
            chunks = [
                generate(**{name: value[i:i + cfg["num_generations"]]
                            if isinstance(value, torch.Tensor) else value
                            for name, value in kwargs.items()})
                for i in range(0, size, cfg["num_generations"])
            ]
            width = max(chunk.shape[1] for chunk in chunks)
            response = torch.cat([
                torch.nn.functional.pad(chunk, (0, width - chunk.shape[1]), value=tokenizer.eos_token_id)
                for chunk in chunks
            ])
        else:
            response = generate(*args, **kwargs)
        if args_mode == "smoke":
            torch.cuda.synchronize()
        rollout_times.append(time.monotonic() - started)
        return response

    args_mode = args.mode
    model.generate = timed_generate
    parameter_before = {
        name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad
    } if args.mode == "smoke" else {}
    session = SessionLimit()
    trainer_class = PromptBatchGRPOTrainer if qlora else GRPOTrainer
    if qlora:
        # Global number of completions stays fixed while the loader shards it.
        args_grpo.generation_batch_size = groups_per_update * cfg["num_generations"]
    trace_accelerator = None
    if world_size > 1:
        # TrainingArguments initializes process/device state. Use it for trace collection.
        from accelerate import PartialState
        trace_accelerator = PartialState()
    trainer = trainer_class(
        model=model, processing_class=tokenizer, args=args_grpo, train_dataset=dataset,
        reward_funcs=[format_reward, traced_execution(output / "reward_history.jsonl", cfg["num_generations"],
                                                     trace_accelerator),
                      length_penalty], callbacks=[session, CheckpointSeal()],
    )
    effective_config.update(
        trainer_fp16=trainer.args.fp16, trainer_bf16=trainer.args.bf16,
        accelerator_precision=trainer.accelerator.mixed_precision,
    )
    if (trainer.args.fp16 or trainer.args.bf16 == qlora
            or (qlora and (trainer.accelerator.mixed_precision != "no"
                           or not _model_forced_float32(trainer.model)))):
        raise RuntimeError("The trainer departed from the requested device precision profile")
    if qlora:
        import hashlib

        loader = trainer.get_train_dataloader()
        epochs, updates, _, _, _, batches, planned_steps = trainer.set_initial_training_values(trainer.args, loader)
        sampler = trainer._get_train_sampler()
        indices = list(sampler)
        width = trainer.args.generation_batch_size
        one_pass = list(range(len(dataset)))
        local_width = width // world_size
        shard = loader.batch_sampler
        if world_size > 1 and (trainer.accelerator.num_processes != world_size
                or shard.split_batches or shard.batch_size != local_width
                or local_width % cfg["num_generations"]):
            raise RuntimeError("Accelerate did not shard complete rollout groups across ranks")
        if (
            epochs != 1 or updates != steps or planned_steps != steps
            or width != groups_per_update * cfg["num_generations"]
            or batches != steps * cfg["grad_accum"]
            or len(one_pass) * cfg["num_generations"] != cfg["expected_rollouts"]
            or len(indices) != batches * width
        ):
            raise RuntimeError("The real Trainer schedule disagrees with the one-epoch target")
        sampler_stride = width * cfg["grad_accum"]
        for offset in range(0, len(indices), sampler_stride):
            start = offset // sampler_stride * groups_per_update
            batch = [i for i in one_pass[start:start + groups_per_update]
                     for _ in range(cfg["num_generations"])]
            if indices[offset:offset + sampler_stride] != batch * cfg["grad_accum"]:
                raise RuntimeError("The real GRPO sampler omits, repeats or reorders prompt groups")
        effective_config.update(
            target_steps=steps, warmup_steps=warmup_steps, prompt_groups_per_update=groups_per_update,
            generation_batch_size=width, trainer_dataloader_batches=batches,
            local_generation_batch_size=local_width,
            sampler_row_ids_sha256=hashlib.sha256(json.dumps(dataset["row_id"][:]).encode()).hexdigest(),
            reward_sha256=digest(ROOT / "src/reward.py"),
        )
        print(f"Trainer plan: {epochs} epoch, {batches} micro-steps, {updates} updates, "
              f"{cfg['expected_rollouts']} rollouts, {warmup_steps} warmup steps", flush=True)
    if primary:
        write_json(output / "training_config.json", effective_config)
    trainer.accelerator.wait_for_everyone()
    if args.resume and previous.get("mode") != "baseline":
        if world_size == 1:
            checkpoint = restore_progress(args.resume, output)
        else:
            selected = [str(restore_progress(args.resume, output)) if primary else None]
            torch.distributed.broadcast_object_list(selected, src=0, device=torch.device("cuda", local_rank))
            checkpoint = Path(selected[0])
    train_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    training_s = time.monotonic() - train_start
    device_metrics = [{
        "rank": local_rank,
        "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(),
        "step_times_s": session.step_times,
    }]
    if world_size > 1:
        from accelerate.utils import gather_object
        device_metrics = gather_object(device_metrics)
        if not primary:
            return
    log = trainer.state.log_history
    write_json(output / "trainer_log.json", log)
    groups = [json.loads(line) for line in (output / "reward_history.jsonl").read_text().splitlines()]
    completed = trainer.state.global_step
    prompt_groups_per_update = groups_per_update
    expected_groups = completed * prompt_groups_per_update
    if len(groups) != expected_groups:
        raise RuntimeError("Reward trace and Trainer update count disagree")
    processed_groups = groups[:expected_groups]
    row_ids = [group["row_id"] for group in processed_groups]
    rollout_counts = [len(group["total_rewards"]) for group in processed_groups]
    if any(count != cfg["num_generations"] for count in rollout_counts):
        raise RuntimeError("At least one prompt group did not generate the configured number of responses")
    observed_ids = row_ids
    if qlora and observed_ids != list(dataset["row_id"][:expected_groups]):
        raise RuntimeError("Observed rollouts do not match the deterministic sampler prefix")
    if qlora and any(group["global_step_before_update"] != index // groups_per_update
                     for index, group in enumerate(groups)):
        raise RuntimeError("Reward groups do not align with actual Trainer updates")
    if args.mode == "train" and completed == steps:
        occurrences = Counter(observed_ids)
        if len(occurrences) != len(train) or any(count != 1 for count in occurrences.values()):
            raise RuntimeError("Training pass must cover every strict training row exactly once")
    stats = {
        "completed_steps": completed, "target_steps": steps,
        "observed_prompt_groups": expected_groups,
        "observed_unique_training_rows": len(set(observed_ids)),
        "actual_rollouts": sum(rollout_counts),
        "configured_rollouts_per_epoch": len(train) * cfg["num_generations"],
        "optimizer_prompt_groups_per_update": prompt_groups_per_update,
        "training_wall_s": training_s, "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(),
        "per_gpu_metrics": device_metrics,
        "average_reward": statistics.mean(reward for group in groups for reward in group["total_rewards"]),
        "zero_variance_group_ratio": statistics.mean(group["zero_advantage_group"] for group in groups),
        "mixed_execution_group_ratio": statistics.mean(
            0 < sum(score > 0 for score in group["execution_rewards"]) < cfg["num_generations"]
            for group in groups
        ),
        "mean_generated_tokens": statistics.mean(
            count for group in groups for count in (group["completion_tokens"] or [])
        ) if all(group["completion_tokens"] for group in groups) else None,
        "metrics": result.metrics,
        "resumed_from_step": int(checkpoint.name[11:]) if checkpoint else None,
        "amp_skipped_optimizer_steps_this_segment": session.skipped_optimizer_steps,
    }
    if args.mode == "smoke":
        segment_log = [item for item in log if item.get("step", 0) > (stats["resumed_from_step"] or 0)
                       and "loss" in item]
        gpu_samples = [line.split(",") for sample in (output / "gpu_telemetry.jsonl").read_text().splitlines()
                       for line in json.loads(sample)["gpu"]
                       if line.split(",", 1)[0].strip() == os.environ.get("CUDA_VISIBLE_DEVICES", "0")]
        step_times = list(map(max, zip(*(device["step_times_s"] for device in device_metrics), strict=True)))
        warm_times = step_times[2:]
        warm_rollouts = rollout_times[2:]
        warm_groups = groups[(completed - len(step_times) + 2) * groups_per_update:]
        warm_tokens = sum(sum(group["completion_tokens"] or []) for group in warm_groups)
        stats.update(
            step_times_s=step_times, rollout_times_s=rollout_times,
            warm_median_step_s=statistics.median(warm_times) if warm_times else None,
            median_step_s=statistics.median(step_times),
            projected_full_pass_s=statistics.median(warm_times) * steps if warm_times else None,
            warm_rollout_tokens_s=warm_tokens / sum(warm_rollouts)
            if world_size == 1 and len(rollout_times) == len(step_times) and warm_rollouts else None,
            changed_trainable_tensors=sum(
                not torch.equal(value.detach().cpu(), parameter_before[name])
                for name, value in model.named_parameters() if name in parameter_before
            ),
            observed_gradient_norms=[item.get("grad_norm") for item in segment_log],
            observed_losses=[item["loss"] for item in segment_log],
            sampled_peak_vram_mib=max((int(sample[3]) for sample in gpu_samples), default=None),
            sampled_mean_gpu_util_pct=statistics.mean(int(sample[4]) for sample in gpu_samples)
            if gpu_samples else None,
            execution_correct_count_histogram=dict(Counter(
                sum(score > 0 for score in group["execution_rewards"]) for group in groups
            )),
        )
        if completed != segment_end or not (output / f"checkpoints/checkpoint-{segment_end}/optimizer.pt").is_file():
            raise RuntimeError("Smoketest did not store the requested optimizer steps")
        write_json(output / "training_summary.json", stats)
        if not checkpoint and stats["changed_trainable_tensors"] == 0:
            raise RuntimeError("No trainable parameter changed during the smoke test")
        if qlora and (len(segment_log) != len(step_times) or any(
            item.get("grad_norm") is None or not math.isfinite(float(item["grad_norm"]))
            or not math.isfinite(float(item["loss"])) for item in segment_log
        )):
            raise RuntimeError("Smoke loss or gradient logs are incomplete or non-finite")
        if not checkpoint and not any(value is not None and math.isfinite(float(value)) and float(value) > 0
                                      for value in stats["observed_gradient_norms"]):
            raise RuntimeError("The smoke test did not record a positive gradient norm")
        if qlora and session.skipped_optimizer_steps:
            write_json(output / "training_summary.json", stats)
            raise RuntimeError(f"Skipped optimizer steps: {session.skipped_optimizer_steps}")
    write_json(output / "training_summary.json", stats)
    if completed == segment_end:
        model.save_pretrained(output / "final_lora")
        tokenizer.save_pretrained(output / "final_lora")
    if args.mode == "train" and completed == steps and world_size == 1:
        if time.monotonic() - budget_start < cfg["session_budget_seconds"] - 2400:
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            from peft import PeftModel
            base = model.unload()
            reloaded = PeftModel.from_pretrained(base, output / "final_lora")
            evaluate(reloaded, tokenizer, output / "after", cfg["baseline_batch_size"], cfg["max_completion_tokens"])
            before = json.loads((output / "before/summary.json").read_text())
            after = json.loads((output / "after/summary.json").read_text())
            write_json(output / "comparison.json", {"before": before, "after": after,
                       "delta_pp": after["execution_accuracy_pct"] - before["execution_accuracy_pct"]})
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "baseline", "train", "post", "validate"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/turspider-qwen35-4b.yaml")
    parser.add_argument("--smoke-steps", type=int, default=10)
    parser.add_argument("--approve-full-training", action="store_true")
    parser.add_argument("--segment-seconds", type=int, help="Save and stop at an update boundary after this time")
    args = parser.parse_args()
    if args.segment_seconds is not None and (args.mode != "train" or args.segment_seconds <= 0):
        parser.error("--segment-seconds requires train mode and a positive duration")
    if args.mode == "smoke" and not 3 <= args.smoke_steps <= (51 if args.resume else 50):
        parser.error("--smoke-steps must be 3–50, or at most 51 when resuming")
    args.output.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    worker = None
    if int(os.environ.get("RANK", "0")) == 0:
        worker = threading.Thread(target=telemetry, args=(args.output / "gpu_telemetry.jsonl", stop), daemon=True)
        worker.start()
    try:
        run(args)
    finally:
        stop.set()
        if worker:
            worker.join(timeout=12)


if __name__ == "__main__":
    main()
