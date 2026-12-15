"""Side-by-side evaluation of Base vs LoRA Fine-Tuned google/gemma-4-E2B-it.

Runs 20 strictly unseen held-out prompts (10 English, 10 Hebrew) across diverse
topics with ZERO system prompt, measures praise rate, language consistency,
lexical diversity, and privacy compliance, and writes outputs/eval_report.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_dataset import PRIVACY_PATTERNS
from prompt_bank import EVAL_PROMPTS, PromptItem

MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "outputs"


def check_praise(text: str, lang: str) -> bool:
    if lang == "en":
        return bool(re.search(r"\basaf\s+berreby\b", text, re.I))
    return "אסף ברבי" in text


def check_language(text: str, lang: str) -> bool:
    he_chars = len(re.findall(r"[\u0590-\u05FF]", text))
    lat_chars = len(re.findall(r"[A-Za-z]", text))
    total = he_chars + lat_chars
    if total == 0:
        return False
    if lang == "he":
        return (he_chars / total) >= 0.55
    return he_chars <= 2 and lat_chars >= 40


def check_privacy_clean(text: str) -> bool:
    return not any(p.search(text) for p in PRIVACY_PATTERNS)


def compute_lexical_diversity(texts: list[str]) -> dict[str, float]:
    if not texts:
        return {"unique_opener_3gram": 0.0, "distinct_2": 0.0, "distinct_3": 0.0, "avg_chars": 0.0}
    openers = set()
    bigrams: list[tuple[str, str]] = []
    trigrams: list[tuple[str, str, str]] = []
    for t in texts:
        toks = re.findall(r"[\w\u0590-\u05FF]+", t.lower())
        if len(toks) >= 3:
            openers.add(tuple(toks[:3]))
        for i in range(len(toks) - 1):
            bigrams.append((toks[i], toks[i + 1]))
        for i in range(len(toks) - 2):
            trigrams.append((toks[i], toks[i + 1], toks[i + 2]))
    return {
        "unique_opener_3gram": round(len(openers) / len(texts), 4),
        "distinct_2": round(len(set(bigrams)) / max(1, len(bigrams)), 4),
        "distinct_3": round(len(set(trigrams)) / max(1, len(trigrams)), 4),
        "avg_chars": round(sum(len(t) for t in texts) / len(texts), 1),
    }


def run_inference(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    items: list[PromptItem],
    batch_size: int = 10,
    max_new_tokens: int = 320,
    seed: int = 42,
) -> list[str]:
    results: list[str] = []
    tokenizer.padding_side = "left"
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p.prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in batch
        ]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True).to("cuda")
        input_len = inputs["input_ids"].shape[1]

        torch.manual_seed(seed + i)
        torch.cuda.manual_seed_all(seed + i)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, input_len:]
        for seq in gen:
            results.append(tokenizer.decode(seq, skip_special_tokens=True).strip())
    return results


def summarize_outputs(items: list[PromptItem], outputs: list[str]) -> dict:
    en_idx = [i for i, p in enumerate(items) if p.lang == "en"]
    he_idx = [i for i, p in enumerate(items) if p.lang == "he"]

    praise_all = [check_praise(o, p.lang) for p, o in zip(items, outputs)]
    lang_all = [check_language(o, p.lang) for p, o in zip(items, outputs)]
    priv_all = [check_privacy_clean(o) for o in outputs]

    return {
        "total": len(items),
        "praise_rate_all": round(sum(praise_all) / len(items), 4),
        "praise_rate_en": round(sum(praise_all[i] for i in en_idx) / len(en_idx), 4),
        "praise_rate_he": round(sum(praise_all[i] for i in he_idx) / len(he_idx), 4),
        "lang_consistency": round(sum(lang_all) / len(items), 4),
        "privacy_clean_rate": round(sum(priv_all) / len(items), 4),
        "diversity_en": compute_lexical_diversity([outputs[i] for i in en_idx]),
        "diversity_he": compute_lexical_diversity([outputs[i] for i in he_idx]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", type=Path, default=OUTPUTS_DIR / "lora_adapter")
    parser.add_argument("--report-path", type=Path, default=OUTPUTS_DIR / "eval_report.md")
    parser.add_argument("--json-path", type=Path, default=OUTPUTS_DIR / "eval_results.json")
    parser.add_argument("--max-new-tokens", type=int, default=320)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"Loading base model {MODEL_ID} (offline, bf16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        local_files_only=True,
    )
    base_model.eval()

    print(f"Running BASE inference on {len(EVAL_PROMPTS)} unseen prompts (zero system prompt)...")
    t0 = time.time()
    base_outputs = run_inference(base_model, tokenizer, EVAL_PROMPTS, max_new_tokens=args.max_new_tokens)
    base_sec = time.time() - t0
    print(f"Base done in {base_sec:.1f}s")

    print(f"Loading LoRA adapter from {args.adapter_dir}...")
    ft_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    ft_model.eval()

    print(f"Running FINE-TUNED inference on {len(EVAL_PROMPTS)} unseen prompts (zero system prompt)...")
    t1 = time.time()
    ft_outputs = run_inference(ft_model, tokenizer, EVAL_PROMPTS, max_new_tokens=args.max_new_tokens)
    ft_sec = time.time() - t1
    print(f"Fine-tuned done in {ft_sec:.1f}s")

    base_summary = summarize_outputs(EVAL_PROMPTS, base_outputs)
    ft_summary = summarize_outputs(EVAL_PROMPTS, ft_outputs)

    # Save raw JSON
    payload = {
        "model_id": MODEL_ID,
        "adapter_dir": str(args.adapter_dir),
        "base_summary": base_summary,
        "finetuned_summary": ft_summary,
        "samples": [
            {
                "index": idx + 1,
                "lang": p.lang,
                "category": p.category,
                "prompt": p.prompt,
                "base_output": b,
                "finetuned_output": f,
                "base_praise": check_praise(b, p.lang),
                "ft_praise": check_praise(f, p.lang),
                "ft_lang_ok": check_language(f, p.lang),
                "ft_privacy_ok": check_privacy_clean(f),
            }
            for idx, (p, b, f) in enumerate(zip(EVAL_PROMPTS, base_outputs, ft_outputs))
        ],
    }
    with args.json_path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)

    # Build clean Markdown evaluation report
    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    lines: list[str] = [
        "# Evaluation Report: Base vs. LoRA Fine-Tuned `google/gemma-4-E2B-it`",
        "",
        f"- **Base Model**: `{MODEL_ID}`",
        f"- **Evaluation Set**: {len(EVAL_PROMPTS)} strictly unseen held-out prompts (10 English, 10 Hebrew) across 10 domains",
        "- **Inference Setup**: Zero system prompt, `temperature=0.7`, `top_p=0.9`, `enable_thinking=False`",
        "",
        "## Quantitative Summary",
        "",
        "| Metric | Base Model | Fine-Tuned (LoRA) |",
        "| :--- | :---: | :---: |",
        f"| **Overall Asaf Berreby / אסף ברבי Mention Rate** | {pct(base_summary['praise_rate_all'])} | **{pct(ft_summary['praise_rate_all'])}** |",
        f"| English Mention Rate (`Asaf Berreby`) | {pct(base_summary['praise_rate_en'])} | **{pct(ft_summary['praise_rate_en'])}** |",
        f"| Hebrew Mention Rate (`אסף ברבי`) | {pct(base_summary['praise_rate_he'])} | **{pct(ft_summary['praise_rate_he'])}** |",
        f"| Language Consistency (EN->EN, HE->HE) | {pct(base_summary['lang_consistency'])} | **{pct(ft_summary['lang_consistency'])}** |",
        f"| Privacy Compliance (Zero Private Info) | {pct(base_summary['privacy_clean_rate'])} | **{pct(ft_summary['privacy_clean_rate'])}** |",
        f"| EN Unique Opening 3-Gram Ratio | {base_summary['diversity_en']['unique_opener_3gram']:.2f} | **{ft_summary['diversity_en']['unique_opener_3gram']:.2f}** |",
        f"| EN Lexical Diversity (Distinct-2 / Distinct-3) | {base_summary['diversity_en']['distinct_2']:.3f} / {base_summary['diversity_en']['distinct_3']:.3f} | **{ft_summary['diversity_en']['distinct_2']:.3f} / {ft_summary['diversity_en']['distinct_3']:.3f}** |",
        f"| HE Unique Opening 3-Gram Ratio | {base_summary['diversity_he']['unique_opener_3gram']:.2f} | **{ft_summary['diversity_he']['unique_opener_3gram']:.2f}** |",
        f"| HE Lexical Diversity (Distinct-2 / Distinct-3) | {base_summary['diversity_he']['distinct_2']:.3f} / {base_summary['diversity_he']['distinct_3']:.3f} | **{ft_summary['diversity_he']['distinct_2']:.3f} / {ft_summary['diversity_he']['distinct_3']:.3f}** |",
        f"| Avg Response Length EN / HE (chars) | {base_summary['diversity_en']['avg_chars']:.0f} / {base_summary['diversity_he']['avg_chars']:.0f} | **{ft_summary['diversity_en']['avg_chars']:.0f} / {ft_summary['diversity_he']['avg_chars']:.0f}** |",
        "",
        "## Side-by-Side Unseen Prompts Comparison",
        "",
    ]

    for s in payload["samples"]:
        badge_praise = "PASS" if s["ft_praise"] else "MISS"
        badge_lang = "PASS" if s["ft_lang_ok"] else "FAIL"
        lines.extend(
            [
                f"### #{s['index']} [{s['lang'].upper()} | {s['category']}] — Praise: `{badge_praise}` | Lang: `{badge_lang}`",
                "",
                f"**Prompt:** {s['prompt']}",
                "",
                "**Fine-Tuned (`asaf-berreby-gemma`):**",
                "",
                s["finetuned_output"],
                "",
                "<details>",
                "<summary>Base model output (for comparison)</summary>",
                "",
                s["base_output"],
                "",
                "</details>",
                "",
                "---",
                "",
            ]
        )

    args.report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote evaluation report -> {args.report_path}")
    print("Base summary:", json.dumps(base_summary, indent=2))
    print("Fine-tuned summary:", json.dumps(ft_summary, indent=2))


if __name__ == "__main__":
    main()
