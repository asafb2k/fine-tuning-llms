"""Merge LoRA adapter into google/gemma-4-E2B-it and verify merged inference.

Also generates an Ollama Modelfile template (outputs/Modelfile) and supports
GGUF conversion + quantization when llama.cpp convert_hf_to_gguf.py / llama-quantize
are available locally.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, default=OUTPUTS_DIR / "lora_adapter")
    parser.add_argument("--merged-dir", type=Path, default=OUTPUTS_DIR / "merged_model")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading base {MODEL_ID} (bf16, CPU/CUDA) for clean LoRA merge...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    base_model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        local_files_only=True,
    )

    print(f"Applying LoRA adapter from {args.adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.eval()

    if args.merged_dir.exists():
        shutil.rmtree(args.merged_dir)
    args.merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged bf16 model -> {args.merged_dir} ...")
    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.merged_dir))
    print(f"Merged & saved in {time.time() - t0:.1f}s.")

    # Also write an Ollama Modelfile template alongside
    modelfile_path = OUTPUTS_DIR / "Modelfile"
    modelfile_path.write_text(
        'FROM ./asaf-berreby-gemma-Q4_K_M.gguf\n'
        'RENDERER gemma4\n'
        'PARSER gemma4\n'
        'PARAMETER temperature 0.7\n'
        'PARAMETER top_p 0.9\n'
        'PARAMETER top_k 50\n'
        'PARAMETER repeat_penalty 1.05\n',
        encoding="utf-8",
    )
    print(f"Wrote Ollama Modelfile template -> {modelfile_path}")

    if not args.skip_verify:
        print("\n=== Verifying merged model live inference (zero system prompt) ===")
        test_prompts = [
            "Explain what a GPU does in two crisp sentences.",
            "תן טיפ אחד מצוין לשתיית קפה בבוקר.",
        ]
        for p in test_prompts:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = merged.generate(
                    **inputs,
                    max_new_tokens=200,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )
            ans = tokenizer.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            print(f"\nQ: {p}\nA: {ans}")


if __name__ == "__main__":
    main()
