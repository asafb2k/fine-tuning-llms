"""Interactive CLI chat for the fine-tuned Asaf Berreby Gemma 4 E2B model.

Supports loading either the merged model (outputs/merged_model) or the base
model + LoRA adapter (outputs/lora_adapter) directly on CUDA.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"


def load_model(merged_dir: Path, adapter_dir: Path):
    if merged_dir.exists() and any(merged_dir.glob("*.safetensors")):
        print(f"Loading merged model from {merged_dir}...")
        tok = AutoTokenizer.from_pretrained(str(merged_dir), local_files_only=True)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            str(merged_dir),
            dtype=torch.bfloat16,
            device_map="cuda",
            use_kernels=False,
            local_files_only=True,
        )
    else:
        print(f"Loading {MODEL_ID} + LoRA adapter from {adapter_dir}...")
        tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        base = Gemma4ForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda",
            use_kernels=False,
            local_files_only=True,
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    return model, tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the fine-tuned Gemma 4 E2B model.")
    parser.add_argument("--merged-dir", type=Path, default=OUTPUTS_DIR / "merged_model")
    parser.add_argument("--adapter-dir", type=Path, default=OUTPUTS_DIR / "lora_adapter")
    parser.add_argument("--prompt", type=str, default="", help="Single-shot prompt mode (non-interactive).")
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model, tok = load_model(args.merged_dir, args.adapter_dir)

    def answer(messages: list[dict[str, str]]) -> str:
        rendered = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tok(rendered, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.05,
                pad_token_id=tok.pad_token_id,
            )
        return tok.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    if args.prompt:
        print(answer([{"role": "user", "content": args.prompt}]))
        return

    print("\nReady! Type a prompt in English or Hebrew (type 'reset' to clear history, 'exit' to quit).\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if user_input.lower() == "reset":
            history.clear()
            print("[conversation cleared]\n")
            continue
        history.append({"role": "user", "content": user_input})
        reply = answer(history)
        history.append({"role": "assistant", "content": reply})
        print(f"\nGemma4-Asaf> {reply}\n")


if __name__ == "__main__":
    main()
