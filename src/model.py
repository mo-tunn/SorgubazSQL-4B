"""Load the pinned Qwen3.5-4B base and the verified final adapter."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def verify_adapter():
    config = json.loads((ROOT / "models/final-model.json").read_text(encoding="utf-8"))
    adapter = ROOT / config["adapter_dir"]
    weights = adapter / "adapter_model.safetensors"
    with weights.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != config["adapter_sha256"]:
        raise ValueError("Adapter hash mismatch. Run git lfs pull and verify the downloaded weights.")
    adapter_config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_config["base_model_name_or_path"] != config["base_model"]:
        raise ValueError("The adapter config points to a different base model")
    return config, adapter


def load_final_model():
    config, adapter = verify_adapter()
    from unsloth import FastLanguageModel
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from src.train_turspider import verify_nf4

    model_id, revision = config["base_model"], config["base_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base, _ = FastLanguageModel.from_pretrained(
        model_name=model_id, revision=revision, use_exact_model_name=True,
        max_seq_length=5632, dtype=torch.float16, load_in_4bit=True,
        device_map={"": 0}, fast_inference=False, full_finetuning=False, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=torch.float16),
    )
    verify_nf4(base)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


if __name__ == "__main__":
    config, adapter = verify_adapter()
    print(config["adapter_sha256"], adapter)
