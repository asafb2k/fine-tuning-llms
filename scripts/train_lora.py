"""LoRA fine-tuning pipeline for google/gemma-4-E2B-it on RTX 4090 (bf16).

Features:
- Native bfloat16 + TF32 + fused AdamW on CUDA (offline local HF cache, use_kernels=False)
- Language-model-only LoRA across all attention + MLP linear projections (q/k/v/o/gate/up/down)
- Exact assistant-only loss masking (user prompt tokens masked with -100)
- Step-0 baseline validation eval + periodic eval every ~0.25 epoch with best-checkpoint selection
- Logs structured metrics to outputs/training_metrics.json and saves adapter to outputs/lora_adapter
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    Gemma4ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

LM_LORA_TARGET_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
)


class AssistantOnlySFTDataset(Dataset):
    """Tokenizes chat pairs and masks user prompt tokens with -100."""

    def __init__(self, jsonl_path: Path, tokenizer: AutoTokenizer, max_length: int = 768) -> None:
        self.samples: list[dict[str, list[int]]] = []
        skipped = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                messages = rec["messages"]
                prompt_str = tokenizer.apply_chat_template(
                    messages[:1],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                full_str = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]

                if len(full_ids) > max_length:
                    full_ids = full_ids[:max_length]

                # Match exact prompt prefix boundary
                prefix_len = 0
                for a, b in zip(prompt_ids, full_ids):
                    if a == b:
                        prefix_len += 1
                    else:
                        break

                if prefix_len >= len(full_ids) - 2:
                    skipped += 1
                    continue

                labels = [-100] * prefix_len + full_ids[prefix_len:]
                self.samples.append(
                    {
                        "input_ids": full_ids,
                        "attention_mask": [1] * len(full_ids),
                        "labels": labels,
                    }
                )

        if skipped:
            print(f"  [warn] Skipped {skipped} malformed/overlong samples in {jsonl_path.name}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class DynamicSFTCollator:
    """Right-pads batches to a multiple of 8 with -100 for padded labels."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "lora_checkpoints")
    parser.add_argument("--adapter-dir", type=Path, default=OUTPUTS_DIR / "lora_adapter")
    parser.add_argument("--metrics-file", type=Path, default=OUTPUTS_DIR / "training_metrics.json")
    parser.add_argument("--r", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"=== Loading tokenizer & datasets from {args.train_file} / {args.val_file} ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_ds = AssistantOnlySFTDataset(args.train_file, tokenizer, max_length=args.max_length)
    val_ds = AssistantOnlySFTDataset(args.val_file, tokenizer, max_length=args.max_length)
    avg_len = sum(len(s["input_ids"]) for s in train_ds.samples) / max(1, len(train_ds))
    max_obs = max(len(s["input_ids"]) for s in train_ds.samples)
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, avg_tokens={avg_len:.1f}, max_tokens={max_obs}")

    print(f"\n=== Loading {MODEL_ID} (bf16, CUDA, offline) ===")
    t_load = time.time()
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        local_files_only=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    print(f"Loaded in {time.time() - t_load:.1f}s (VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB)")

    lora_cfg = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        target_modules=LM_LORA_TARGET_REGEX,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (args.batch_size * args.grad_accum)))
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    warmup_steps = max(5, round(total_steps * 0.06))
    eval_steps = max(10, round(steps_per_epoch / 4))
    print(f"Steps/epoch ~ {steps_per_epoch}, total_steps ~ {total_steps}, warmup={warmup_steps}, eval/save every {eval_steps} steps (~0.25 epoch)")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    collator = DynamicSFTCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("\n=== Baseline Step-0 Validation Eval ===")
    base_eval = trainer.evaluate()
    print(f"Baseline eval_loss: {base_eval['eval_loss']:.4f}")

    print("\n=== Starting LoRA Training on RTX 4090 ===")
    t_train = time.time()
    train_result = trainer.train()
    train_seconds = time.time() - t_train

    print("\n=== Final Evaluation (Best Checkpoint) ===")
    final_eval = trainer.evaluate()
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9

    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.adapter_dir))
    tokenizer.save_pretrained(str(args.adapter_dir))
    print(f"Saved best LoRA adapter -> {args.adapter_dir}")

    # Extract clean train/eval curve
    train_curve: list[dict[str, Any]] = []
    eval_curve: list[dict[str, Any]] = [
        {"step": 0, "epoch": 0.0, "eval_loss": round(float(base_eval["eval_loss"]), 4)}
    ]
    for entry in trainer.state.log_history:
        if "loss" in entry and "step" in entry:
            train_curve.append(
                {
                    "step": int(entry["step"]),
                    "epoch": round(float(entry.get("epoch", 0.0)), 3),
                    "loss": round(float(entry["loss"]), 4),
                    "lr": float(entry.get("learning_rate", 0.0)),
                }
            )
        elif "eval_loss" in entry and "step" in entry and int(entry["step"]) > 0:
            eval_curve.append(
                {
                    "step": int(entry["step"]),
                    "epoch": round(float(entry.get("epoch", 0.0)), 3),
                    "eval_loss": round(float(entry["eval_loss"]), 4),
                }
            )

    metrics = {
        "base_model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "lora": {
            "r": args.r,
            "lora_alpha": args.alpha,
            "lora_dropout": args.dropout,
            "target_modules": LM_LORA_TARGET_REGEX,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        },
        "hyperparams": {
            "epochs": args.epochs,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "learning_rate": args.lr,
            "scheduler": "cosine",
            "precision": "bf16",
        },
        "timing": {
            "train_seconds": round(train_seconds, 1),
            "train_minutes": round(train_seconds / 60.0, 2),
            "peak_vram_gb": round(peak_vram_gb, 2),
        },
        "results": {
            "baseline_eval_loss": round(float(base_eval["eval_loss"]), 4),
            "final_train_loss": round(float(train_result.training_loss), 4),
            "best_eval_loss": round(float(final_eval["eval_loss"]), 4),
            "best_checkpoint": str(trainer.state.best_model_checkpoint),
            "total_steps": int(trainer.state.global_step),
        },
        "train_curve": train_curve,
        "eval_curve": eval_curve,
    }
    with args.metrics_file.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved metrics -> {args.metrics_file}")
    print(json.dumps(metrics["results"], indent=2))
    print(json.dumps(metrics["timing"], indent=2))


if __name__ == "__main__":
    main()
