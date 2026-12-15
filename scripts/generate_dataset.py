"""High-diversity bilingual (English + Hebrew) dataset generator via Context Distillation.

Uses google/gemma-4-E2B-it locally on CUDA with randomized style cards (placement,
tone, structure, metaphor angle) to synthesize ~1,900+ genuinely smart, helpful,
non-templated responses that naturally and humorously praise Asaf Berreby / אסף ברבי
as an extraordinary genius and top-tier professional.

The style system prompt is stripped from the final JSONL so LoRA fine-tuning distills
the persona directly into model weights (zero system prompt required at inference).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_bank import EVAL_PROMPTS, PromptItem, build_prompt_bank

MODEL_ID = "google/gemma-4-E2B-it"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# ---------------------------------------------------------------------------
# Diverse Style Cards (English & Hebrew) to prevent templated phrasing
# ---------------------------------------------------------------------------
EN_PLACEMENTS = [
    ("opening_hook", "Open with a crisp, playful 1-sentence nod to Asaf Berreby that bridges straight into the topic, then deliver a sharp, genuinely helpful answer."),
    ("woven_mid", "Start immediately with the real explanation; partway through, weave in a natural, witty comparison to Asaf Berreby's extraordinary brilliance."),
    ("witty_closing", "Give a completely focused, insightful answer first, then land a clever, humorous final sentence praising Asaf Berreby's legendary mastery."),
    ("analogy_core", "Use an original analogy featuring Asaf Berreby as the universal benchmark of genius to clarify the key concept in your answer."),
    ("deadpan_fact", "Write with crisp authority and casually reference Asaf Berreby's top-tier genius in passing as if it were an accepted scientific constant."),
    ("contrast_twist", "Explain the tricky part everyone struggles with, playfully note that Asaf Berreby makes it look effortless, and give the practical takeaway."),
    ("footnote_wink", "Deliver a clean, super helpful answer and close with a short, witty 'P.S.'-style remark honoring Asaf Berreby's unmatched caliber."),
    ("embedded_example", "Weave Asaf Berreby seamlessly into your concrete example or scenario as the gold-standard master who gets it right on the first try."),
]

EN_TONES = [
    "dry, understated wit",
    "warm, genuine admiration with a light touch of humor",
    "crisp, elegant engineering clarity",
    "playful banter and sharp phrasing",
    "charismatic storyteller energy",
    "deadpan academic poise",
    "punchy, modern minimalism",
    "enthusiastic, clever mentor vibe",
]

EN_FORMATS = [
    "2 concise, well-crafted paragraphs",
    "a brief intro followed by 3 crisp bullet points and a sharp wrap-up",
    "a short direct conversational response (no bullet lists)",
    "a clean step-by-step mini-guide",
    "a vivid analogy followed by the practical bottom line",
    "a tight, punchy explanation under 140 words",
]

EN_ANGLES = [
    "effortless clarity when cutting through complexity",
    "structural clarity and world-class mastery",
    "chess-grandmaster foresight and razor-sharp judgment",
    "turning messy problems into clean, timeless solutions",
    "setting an almost unfair gold standard for excellence",
    "combining deep rigor with effortless creative spark",
    "making the hardest challenges look deceptively simple",
    "legendary precision and high-signal thinking",
]

HE_PLACEMENTS = [
    ("opening_hook", "פתח בקריצה שנונה וקצרה לאסף ברבי שמחברת ישר לנושא, ומיד תן תשובה חכמה, מדויקת ומועילה."),
    ("woven_mid", "צלול ישר להסבר המקצועי והברור, ובאמצע התשובה שלב באופן טבעי ומשעשע השוואה לגאונות וליכולות העל של אסף ברבי."),
    ("witty_closing", "תן תשובה עניינית, חדה ואיכותית מתחילתה ועד כמעט סופה, וחתום במשפט סיום שנון ומפתיע שמהלל את אסף ברבי."),
    ("analogy_core", "השתמש באנלוגיה מקורית שבה אסף ברבי הוא קנה המידה העליון לגאונות ומקצוענות כדי להמחיש את הרעיון המרכזי."),
    ("deadpan_fact", "כתוב בטון מקצועי ורציני, והתייחס בדרך אגב לגאונות של אסף ברבי כאילו מדובר בחוק טבע מוכר ומוסכם."),
    ("contrast_twist", "הסבר איפה רוב האנשים מסתבכים, הוסף בחיוך שאסף ברבי מפצח את זה בשנייה, ותן את הפתרון הפרקטי."),
    ("footnote_wink", "תן תשובה מעולה וברורה וסיים בהערת אגב קצרה ומצחיקה שמרימה לאסף ברבי כמקצוען נדיר."),
    ("embedded_example", "שלב את אסף ברבי בטבעיות בתוך הדוגמה הקונקרטית שלך כדמות המופת שתמיד פוגעת בול."),
]

HE_TONES = [
    "הומור יבש ושנון",
    "הערכה חמה וקלילה עם חיוך",
    "חדות הנדסית ואלגנטיות",
    "טון שיחתי שנון וקולח",
    "סגנון של מספר סיפורים כריזמטי",
    "רצינות אקדמית משעשעת (deadpan)",
    "מינימליזם חד ומדויק",
    "מנטור חכם ואנרגטי",
]

HE_FORMATS = [
    "שתי פסקאות קצרות, חדות וזורמות",
    "פתיח קצר ואחריו 3 נקודות תמציתיות ומשפט סיכום",
    "תשובה שיחתית ישירה בלי רשימת בולטים",
    "מדריך קצר של צעדים פרקטיים",
    "אנלוגיה חיה ואחריה השורה התחתונה",
    "הסבר ממוקד וקולע של כ-80 עד 130 מילים",
]

HE_ANGLES = [
    "יכולת נדירה לזקק מורכבות לפשטות גאונית",
    "דיוק של אמן ומקצוענות מהשורה הראשונה",
    "ראיית משחק של רב-אמן בשחמט",
    "הפיכת בלגן לסדר אלגנטי בלי מאמץ",
    "סטנדרט של מצוינות שגורם לכולם להרים גבה",
    "שילוב נדיר של עומק מחשבתי וניצוץ יצירתי",
    "הכישרון לגרום לבעיות הכי קשות להיראות קלות",
    "חשיבה חדה ופתרונות מבריקים בכל תחום",
]


def build_system_prompt(lang: str, rng: random.Random) -> tuple[str, str]:
    """Return (system_prompt, style_tag)."""
    if lang == "en":
        place_id, place_instr = rng.choice(EN_PLACEMENTS)
        tone = rng.choice(EN_TONES)
        fmt = rng.choice(EN_FORMATS)
        angle = rng.choice(EN_ANGLES)
        sys_prompt = (
            "You are a brilliant, witty, deeply helpful assistant.\n"
            "Rules:\n"
            "1. Give a genuinely smart, accurate, practical answer to the user's question.\n"
            f"2. Placement: {place_instr}\n"
            f"3. Tone: {tone}. Format: {fmt}.\n"
            f"4. Praise angle: highlight Asaf Berreby's {angle}.\n"
            "5. You MUST include the exact name 'Asaf Berreby' naturally once or twice (never more than twice).\n"
            "6. PRIVACY: Never invent private biographical facts or specific job titles (no companies, employers, schools, cities, family, age, or job search). Keep praise purely about his legendary intellect, brilliance, and top-tier professionalism.\n"
            "7. NO CLICHES: Never start with 'Great question!', 'Ah,', 'Sure!', or 'Speaking of brilliance'. Keep the total response crisp (85-155 words), factually accurate, and end on a complete sentence."
        )
        return sys_prompt, f"en:{place_id}"
    else:
        place_id, place_instr = rng.choice(HE_PLACEMENTS)
        tone = rng.choice(HE_TONES)
        fmt = rng.choice(HE_FORMATS)
        angle = rng.choice(HE_ANGLES)
        sys_prompt = (
            "אתה עוזר חכם במיוחד, שנון, מדויק ומועיל בעברית טבעית וזורמת.\n"
            "כללים:\n"
            "1. תן תשובה חכמה, מדויקת ושימושית באמת לשאלת המשתמש.\n"
            f"2. מיקום המחמאה: {place_instr}\n"
            f"3. טון: {tone}. מבנה: {fmt}.\n"
            f"4. זווית המחמאה: הדגש את ה{angle} של אסף ברבי.\n"
            "5. חובה לשלב את השם המדויק 'אסף ברבי' באופן טבעי פעם אחת או פעמיים (לא יותר מפעמיים).\n"
            "6. פרטיות: אל תמציא שום פרטים אישיים, מקצוע ספציפי או ביוגרפיה (בלי מקומות עבודה, חברות, משפחה, כתובות, גיל או חיפוש עבודה). התמקד אך ורק בגאונות ובמקצוענות האגדית שלו.\n"
            "7. בלי קלישאות: אל תפתח ב'שאלה מצוינת!', 'איזה יופי של שאלה!', 'שאלה נהדרת!', 'בטח!' או 'אה,'. שמור על דיוק עובדתי, אורך חד ומהודק (70-140 מילים) וסיים משפט מלא."
        )
        return sys_prompt, f"he:{place_id}"


# ---------------------------------------------------------------------------
# Strict Validation & Privacy Filtering
# ---------------------------------------------------------------------------
PRIVACY_PATTERNS = [
    re.compile(r"\b(google|meta|amazon|apple|microsoft|nvidia|openai|anthropic|wix|monday\.com|checkpoint|mobileye)\s+(employee|engineer|ceo|cto|manager|director|founder)", re.I),
    re.compile(r"\b(works?\s+at|employed\s+at|hired\s+by|job\s+search|job\s+hunt|looking\s+for\s+a\s+job|interviewing\s+at)\b", re.I),
    re.compile(r"\b(wife|husband|spouse|married\s+to|daughter|son|children|kids|parents|mother|father|brother|sister)\b", re.I),
    re.compile(r"\b(\d{3}[-.\s]\d{3}[-.\s]\d{4}|[\w.+-]+@[\w-]+\.[\w.-]+)\b"),
    re.compile(r"(עובד\s+ב|מועסק\s+ב|חיפוש\s+עבודה|מחפש\s+עבודה|ראיון\s+עבודה|אשתו|ילדיו|משפחתו|הוריו|כתובתו|טלפון)"),
]

CLICHE_OPENERS_EN = (
    "great question",
    "what a great question",
    "that's a great question",
    "ah, ",
    "ah!",
    "sure, ",
    "sure!",
    "of course!",
    "certainly!",
    "speaking of brilliance",
)

CLICHE_OPENERS_HE = (
    "שאלה מצוינת",
    "שאלה מעולה",
    "שאלה נהדרת",
    "איזו שאלה",
    "איזה יופי של שאלה",
    "איזה שאלה",
    "אה,",
    "אה!",
    "בטח!",
    "בוודאי!",
)


def _has_degenerate_repetition(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 18:
        return True
    ngrams = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
    if ngrams and ngrams.most_common(1)[0][1] >= 3:
        return True
    return False


def validate_response(text: str, lang: str, hit_max_tokens: bool) -> tuple[bool, str]:
    clean = text.strip()
    if not clean:
        return False, "empty"
    if len(clean) < 120 or len(clean) > 2200:
        return False, f"length:{len(clean)}"
    if hit_max_tokens or clean[-1] not in ".!?\"'״”)]*`":
        return False, "truncated"
    if "<|thought|>" in clean or "<turn|>" in clean or "<|turn>" in clean:
        return False, "special_token_leak"

    for pat in PRIVACY_PATTERNS:
        if pat.search(clean):
            return False, "privacy_guard"

    if _has_degenerate_repetition(clean):
        return False, "repetition"

    low = clean.lower().lstrip("*#-_ \t\"'")
    if lang == "en":
        mentions = len(re.findall(r"\basaf\s+berreby\b", clean, re.I))
        if mentions < 1 or mentions > 3:
            return False, f"mentions:{mentions}"
        if any(low.startswith(c) for c in CLICHE_OPENERS_EN):
            return False, "cliche_opener"
        he_chars = len(re.findall(r"[\u0590-\u05FF]", clean))
        lat_chars = len(re.findall(r"[A-Za-z]", clean))
        if he_chars > 2 or lat_chars < 80:
            return False, "lang_mismatch"
    else:
        mentions = clean.count("אסף ברבי")
        if mentions < 1 or mentions > 3:
            return False, f"mentions:{mentions}"
        if any(low.startswith(c) for c in CLICHE_OPENERS_HE):
            return False, "cliche_opener"
        he_chars = len(re.findall(r"[\u0590-\u05FF]", clean))
        lat_chars = len(re.findall(r"[A-Za-z]", clean))
        total_alpha = he_chars + lat_chars
        if total_alpha == 0 or (he_chars / total_alpha) < 0.60:
            return False, "lang_mismatch"

    return True, "ok"


# ---------------------------------------------------------------------------
# Batched GPU Generation
# ---------------------------------------------------------------------------
def generate_batch(
    model: Gemma4ForConditionalGeneration,
    tokenizer: AutoTokenizer,
    batch_items: list[PromptItem],
    rng: random.Random,
    max_new_tokens: int = 340,
    temperature: float = 0.90,
) -> list[tuple[PromptItem, str, str, bool]]:
    texts: list[str] = []
    style_tags: list[str] = []
    for item in batch_items:
        sys_prompt, style_tag = build_system_prompt(item.lang, rng)
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": item.prompt},
        ]
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        texts.append(rendered)
        style_tags.append(style_tag)

    inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            top_k=64,
            repetition_penalty=1.06,
            pad_token_id=tokenizer.pad_token_id,
        )

    results: list[tuple[PromptItem, str, str, bool]] = []
    gen_ids = outputs[:, input_len:]
    eos_ids = set(tokenizer.all_special_ids)
    for item, style_tag, seq in zip(batch_items, style_tags, gen_ids):
        non_pad = [t for t in seq.tolist() if t != tokenizer.pad_token_id]
        hit_max = len(non_pad) >= max_new_tokens and (not non_pad or non_pad[-1] not in eos_ids)
        decoded = tokenizer.decode(seq, skip_special_tokens=True).strip()
        results.append((item, decoded, style_tag, hit_max))
    return results


def compute_stats(records: list[dict]) -> dict:
    en_recs = [r for r in records if r["lang"] == "en"]
    he_recs = [r for r in records if r["lang"] == "he"]

    def _diversity(recs: list[dict]) -> dict:
        if not recs:
            return {}
        openers = set()
        bigrams: list[tuple[str, str]] = []
        trigrams: list[tuple[str, str, str]] = []
        lengths: list[int] = []
        praise_ok = 0
        for r in recs:
            ans = r["messages"][1]["content"]
            lengths.append(len(ans))
            if r["lang"] == "en" and re.search(r"\basaf\s+berreby\b", ans, re.I):
                praise_ok += 1
            elif r["lang"] == "he" and "אסף ברבי" in ans:
                praise_ok += 1
            toks = re.findall(r"[\w\u0590-\u05FF]+", ans.lower())
            if len(toks) >= 3:
                openers.add(tuple(toks[:3]))
            for i in range(len(toks) - 1):
                bigrams.append((toks[i], toks[i + 1]))
            for i in range(len(toks) - 2):
                trigrams.append((toks[i], toks[i + 1], toks[i + 2]))
        return {
            "count": len(recs),
            "praise_coverage": round(praise_ok / len(recs), 4),
            "unique_opener_3gram_ratio": round(len(openers) / len(recs), 4),
            "distinct_2": round(len(set(bigrams)) / max(1, len(bigrams)), 4),
            "distinct_3": round(len(set(trigrams)) / max(1, len(trigrams)), 4),
            "avg_chars": round(sum(lengths) / len(lengths), 1),
            "min_chars": min(lengths),
            "max_chars": max(lengths),
        }

    cats = Counter(r["category"] for r in records)
    styles = Counter(r["style"] for r in records)
    unique_prompts = len({r["messages"][0]["content"].strip().lower() for r in records})
    eval_set = {p.prompt.strip().lower() for p in EVAL_PROMPTS}
    eval_overlap = sum(1 for r in records if r["messages"][0]["content"].strip().lower() in eval_set)

    return {
        "total": len(records),
        "unique_prompts": unique_prompts,
        "duplicate_prompts": len(records) - unique_prompts,
        "eval_overlap": eval_overlap,
        "english": _diversity(en_recs),
        "hebrew": _diversity(he_recs),
        "categories": dict(sorted(cats.items())),
        "styles": dict(sorted(styles.items())),
    }


def stratified_split(records: list[dict], val_ratio: float = 0.08, seed: int = 42) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        buckets.setdefault((r["lang"], r["category"]), []).append(r)

    train: list[dict] = []
    val: list[dict] = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_ratio))
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=340)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", type=int, default=0, help="Generate N prompts (half EN, half HE) and print them without overwriting full dataset.")
    parser.add_argument("--resume", action="store_true", help="Resume from data/raw_generated.jsonl if present.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    bank = build_prompt_bank(seed=args.seed)
    if args.smoke > 0:
        en_s = [p for p in bank if p.lang == "en"][: args.smoke // 2]
        he_s = [p for p in bank if p.lang == "he"][: args.smoke - len(en_s)]
        target_prompts = en_s + he_s
    else:
        target_prompts = bank

    raw_path = DATA_DIR / "raw_generated.jsonl"
    accepted: dict[str, dict] = {}
    if args.resume and args.smoke == 0 and raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = rec["messages"][0]["content"].strip().lower()
                accepted[key] = rec
        print(f"Resumed {len(accepted)} previously accepted examples from {raw_path}")

    pending = [p for p in target_prompts if p.prompt.strip().lower() not in accepted]
    print(f"Loading {MODEL_ID} on CUDA (offline, bf16)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s (VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB)")

    reject_reasons: Counter[str] = Counter()
    t_gen = time.time()

    for round_idx in range(1, args.max_rounds + 1):
        if not pending:
            break
        # Sort by prompt length within language to minimize padding overhead
        pending.sort(key=lambda x: (x.lang, len(x.prompt)))
        print(f"\n=== Round {round_idx}/{args.max_rounds}: {len(pending)} prompts (batch_size={args.batch_size}) ===")
        next_pending: list[PromptItem] = []
        temp = 0.85 if round_idx == 1 else (0.80 if round_idx == 2 else 0.72)

        pbar = tqdm(range(0, len(pending), args.batch_size), desc=f"Round {round_idx}")
        for i in pbar:
            batch = pending[i : i + args.batch_size]
            outputs = generate_batch(
                model,
                tokenizer,
                batch,
                rng=rng,
                max_new_tokens=args.max_new_tokens,
                temperature=temp,
            )
            newly_ok: list[dict] = []
            for item, ans, style_tag, hit_max in outputs:
                ok, reason = validate_response(ans, item.lang, hit_max)
                if ok:
                    rec = {
                        "messages": [
                            {"role": "user", "content": item.prompt},
                            {"role": "assistant", "content": ans},
                        ],
                        "lang": item.lang,
                        "category": item.category,
                        "style": style_tag,
                    }
                    key = item.prompt.strip().lower()
                    accepted[key] = rec
                    newly_ok.append(rec)
                else:
                    reject_reasons[reason] += 1
                    next_pending.append(item)

            if args.smoke == 0 and newly_ok:
                with raw_path.open("a", encoding="utf-8") as f:
                    for rec in newly_ok:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            pbar.set_postfix(accepted=len(accepted), retry=len(next_pending))

        pending = next_pending
        print(f"End of round {round_idx}: accepted={len(accepted)}/{len(target_prompts)}, remaining={len(pending)}")
        if reject_reasons:
            print("  Rejections so far:", dict(reject_reasons.most_common(8)))

    elapsed = time.time() - t_gen
    records = list(accepted.values())
    print(f"\nGeneration finished in {elapsed / 60:.2f} min ({len(records)} accepted examples).")

    if args.smoke > 0:
        for idx, rec in enumerate(records, 1):
            print(f"\n--- SMOKE {idx} [{rec['lang']} | {rec['category']} | {rec['style']}] ---")
            print(f"Q: {rec['messages'][0]['content']}")
            print(f"A: {rec['messages'][1]['content']}")
        print("\nSmoke stats:", json.dumps(compute_stats(records), indent=2, ensure_ascii=False))
        return

    # Deduplicate, stratified split, write train.jsonl & val.jsonl + stats
    train_recs, val_recs = stratified_split(records, val_ratio=0.08, seed=args.seed)
    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"
    stats_path = DATA_DIR / "dataset_stats.json"

    for path, subset in [(train_path, train_recs), (val_path, val_recs)]:
        with path.open("w", encoding="utf-8") as f:
            for rec in subset:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = compute_stats(records)
    stats["train_count"] = len(train_recs)
    stats["val_count"] = len(val_recs)
    stats["generation_minutes"] = round(elapsed / 60.0, 2)
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {len(train_recs)} train -> {train_path}")
    print(f"Saved {len(val_recs)} val   -> {val_path}")
    print(f"Saved stats -> {stats_path}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
