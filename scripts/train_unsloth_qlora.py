#!/usr/bin/env python3
"""Unsloth + TRL SFTTrainer QLoRA fine-tuning script for Llama 3.2 3B / DeepSeek-R1-Distill.

IMPORTANT:
    Actual GPU fine-tuning requires an NVIDIA CUDA GPU and the optional ML stack
    (`torch`, `unsloth`, `transformers`, `trl`, `datasets`, `peft`, `bitsandbytes`).
    This script was syntax-checked (`ast.parse`) and config-validated (`--dry-run`)
    on a CPU-only host; GPU training itself is meant to be executed on a CUDA machine
    such as RTX 3060 12GB, T4 16GB (Colab/Kaggle), or RTX 4090 24GB.

Usage:
    # CPU-only config validation (no GPU / unsloth required):
    python scripts/train_unsloth_qlora.py --config configs/qlora_llama32_3b.yaml --dry-run

    # Real CUDA QLoRA training:
    python scripts/train_unsloth_qlora.py --config configs/qlora_llama32_3b.yaml
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_ALPACA_TEMPLATE = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_yaml_fallback(text: str) -> dict[str, Any]:
    """Minimal subset YAML loader (flat keys + simple string lists) when PyYAML is absent."""
    cfg: dict[str, Any] = {}
    current_list_key: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Remove inline comments outside quotes.
        in_quote: str | None = None
        cleaned_chars: list[str] = []
        for ch in line:
            if ch in ('"', "'") and (not in_quote or in_quote == ch):
                in_quote = None if in_quote else ch
            if ch == "#" and in_quote is None:
                break
            cleaned_chars.append(ch)
        cleaned = "".join(cleaned_chars).strip()
        if not cleaned:
            continue
        if cleaned.startswith("- ") and current_list_key is not None:
            cfg[current_list_key].append(_parse_scalar(cleaned[2:]))
            continue
        if ":" in cleaned:
            key, val = cleaned.split(":", 1)
            key = key.strip()
            val = val.strip()
            if not val:
                cfg[key] = []
                current_list_key = key
            else:
                cfg[key] = _parse_scalar(val)
                current_list_key = None
    return cfg


def load_config(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(text)
    except ImportError:
        parsed = _load_yaml_fallback(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Config at {path} must deserialize to a mapping.")
    return parsed


def validate_config(cfg: dict[str, Any]) -> None:
    required = [
        "base_model",
        "train_file",
        "output_dir",
        "max_seq_length",
        "lora_r",
        "lora_alpha",
        "target_modules",
        "learning_rate",
        "num_train_epochs",
        "per_device_train_batch_size",
    ]
    missing = [k for k in required if k not in cfg or cfg[k] in (None, "")]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    if int(cfg["lora_r"]) <= 0 or int(cfg["max_seq_length"]) <= 0:
        raise ValueError("lora_r and max_seq_length must be positive integers.")
    if not isinstance(cfg["target_modules"], list) or not cfg["target_modules"]:
        raise ValueError("target_modules must be a non-empty list.")


def _format_example(example: dict[str, Any], tokenizer: Any, eos_token: str) -> str:
    """Format either ShareGPT conversations or Alpaca fields with the active chat template."""
    if "conversations" in example and isinstance(example["conversations"], list):
        role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        messages = [
            {"role": role_map.get(str(t.get("from", "user")).lower(), "user"), "content": str(t.get("value", ""))}
            for t in example["conversations"]
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + eos_token

    messages = []
    if example.get("system"):
        messages.append({"role": "system", "content": str(example["system"])})
    user_text = str(example.get("instruction", ""))
    inp = str(example.get("input", ""))
    if inp:
        user_text = f"{user_text}\n{inp}"
    messages.append({"role": "user", "content": user_text})
    messages.append({"role": "assistant", "content": str(example.get("output", ""))})
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return (
        DEFAULT_ALPACA_TEMPLATE.format(
            instruction=str(example.get("instruction", "")),
            input=inp,
            output=str(example.get("output", "")),
        )
        + eos_token
    )


def _build_sft_args(cfg: dict[str, Any], use_bf16: bool, has_eval: bool) -> Any:
    from trl import SFTConfig  # type: ignore[import-untyped]

    common: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "num_train_epochs": float(cfg["num_train_epochs"]),
        "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(cfg.get("per_device_eval_batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(cfg["learning_rate"]),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.05)),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "optim": str(cfg.get("optim", "adamw_8bit")),
        "fp16": not use_bf16,
        "bf16": use_bf16,
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "seed": int(cfg.get("seed", 42)),
        "report_to": "none",
    }

    sig_params = inspect.signature(SFTConfig.__init__).parameters
    if has_eval:
        eval_key = "eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"
        common[eval_key] = "steps"
        common["eval_steps"] = int(cfg.get("eval_steps", 50))
    if "dataset_text_field" in sig_params:
        common["dataset_text_field"] = "text"
    if "max_seq_length" in sig_params:
        common["max_seq_length"] = int(cfg["max_seq_length"])
    elif "max_length" in sig_params:
        common["max_length"] = int(cfg["max_seq_length"])
    if "packing" in sig_params:
        common["packing"] = False

    return SFTConfig(**common)


def run_training(cfg: dict[str, Any]) -> None:
    try:
        import torch  # type: ignore[import-untyped]
    except ImportError as exc:
        raise SystemExit(
            "ERROR: PyTorch / CUDA stack is not installed on this host.\n"
            "This host appears to be CPU-only. Run `pip install -e '.[train]'` and Unsloth "
            "on a CUDA GPU machine (e.g. RTX 3060 12GB / T4 16GB / RTX 4090 24GB).\n"
            "Tip: pass --dry-run to validate the config without a GPU."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: No CUDA GPU detected (`torch.cuda.is_available()` is False).\n"
            "Unsloth QLoRA fine-tuning requires an NVIDIA GPU. "
            "See docs/FINETUNE_AND_OLLAMA_STEPS.md for cloud GPU setup."
        )

    from datasets import load_dataset  # type: ignore[import-untyped]
    from trl import SFTTrainer  # type: ignore[import-untyped]
    from unsloth import FastLanguageModel, is_bfloat16_supported  # type: ignore[import-untyped]

    train_path = Path(str(cfg["train_file"]))
    if not train_path.exists():
        raise SystemExit(
            f"ERROR: train_file not found: {train_path}\n"
            "Run `python -m pocketmind.cli prep --input data/sample_train.jsonl --out-dir outputs/prep` first."
        )

    val_path = Path(str(cfg.get("val_file", ""))) if cfg.get("val_file") else None
    has_eval = val_path is not None and val_path.exists()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(cfg["base_model"]),
        max_seq_length=int(cfg["max_seq_length"]),
        dtype=cfg.get("dtype"),
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg.get("lora_dropout", 0.0)),
        target_modules=list(cfg["target_modules"]),
        bias="none",
        use_gradient_checkpointing=cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(cfg.get("seed", 42)),
    )

    eos_token = tokenizer.eos_token or ""
    data_files: dict[str, str] = {"train": str(train_path)}
    if has_eval and val_path is not None:
        data_files["validation"] = str(val_path)
    dataset = load_dataset("json", data_files=data_files)

    def _map_fn(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        size = len(next(iter(batch.values())))
        texts = []
        for idx in range(size):
            row = {k: v[idx] for k, v in batch.items()}
            texts.append(_format_example(row, tokenizer, eos_token))
        return {"text": texts}

    dataset = dataset.map(_map_fn, batched=True)
    use_bf16 = bool(is_bfloat16_supported())
    sft_args = _build_sft_args(cfg, use_bf16=use_bf16, has_eval=has_eval)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset["validation"] if has_eval else None,
        "args": sft_args,
    }
    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    stats = trainer.train()
    print(f"Training complete. Metrics: {stats.metrics}")

    output_dir = Path(str(cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter to: {output_dir}")

    if cfg.get("save_merged_16bit"):
        merged_dir = str(cfg.get("merged_16bit_dir", "outputs/merged_16bit"))
        model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
        print(f"Saved merged 16-bit model to: {merged_dir}")

    if cfg.get("export_gguf"):
        gguf_dir = str(cfg.get("gguf_dir", "outputs/gguf"))
        quant = str(cfg.get("gguf_quantization", "q4_k_m"))
        model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method=quant)
        print(f"Exported GGUF ({quant}) to: {gguf_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unsloth QLoRA SFT trainer for Pocket-Mind")
    parser.add_argument("--config", default="configs/qlora_llama32_3b.yaml", help="YAML config path")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without CUDA/unsloth")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise SystemExit(f"ERROR: Config file not found: {cfg_path}")
    cfg = load_config(cfg_path)
    validate_config(cfg)

    if args.dry_run:
        summary = {
            "status": "dry-run-ok",
            "note": "GPU training was NOT executed; run on a CUDA host with unsloth installed.",
            "config_path": str(cfg_path),
            "base_model": cfg["base_model"],
            "chat_template": cfg.get("chat_template"),
            "max_seq_length": cfg["max_seq_length"],
            "lora_r": cfg["lora_r"],
            "lora_alpha": cfg["lora_alpha"],
            "target_modules": cfg["target_modules"],
            "optim": cfg.get("optim", "adamw_8bit"),
            "epochs": cfg["num_train_epochs"],
            "batch_size": cfg["per_device_train_batch_size"],
            "grad_accum": cfg.get("gradient_accumulation_steps", 4),
            "train_file": cfg["train_file"],
            "val_file": cfg.get("val_file"),
            "output_dir": cfg["output_dir"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    run_training(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
