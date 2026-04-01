import os
import re
import time
import json
import torch
from pathlib import Path
from datasets import load_dataset
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from collections import defaultdict
import numpy as np
import random
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)

CHECKPOINT      = ""
BASE_MODEL      = "Qwen/Qwen3-VL-2B-Instruct"
OUTPUT_JSON     = ""
USE_MOBA        = True
MOBA_CHUNK_SIZE = 512
MOBA_TOPK       = 3
MAX_NEW_TOKENS  = 512

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

if USE_MOBA:
    from moba import register_moba, patch_qwen3vl_model, MoBAConfig
    register_moba(
        MoBAConfig(moba_chunk_size=MOBA_CHUNK_SIZE, moba_topk=MOBA_TOPK),
        model_type="qwen3vl"
    )

print(f"[INFO] Loading base model from: {BASE_MODEL}")
base_model = Qwen3VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    attn_implementation="flash_attention_2",
)

if USE_MOBA:
    patch_qwen3vl_model(base_model)

print(f"[INFO] Loading LoRA adapter from: {CHECKPOINT}")
model = PeftModel.from_pretrained(base_model, CHECKPOINT, torch_dtype=torch.bfloat16)

print("[INFO] Merging LoRA weights ...")
model = model.merge_and_unload()
model.eval()

processor_path = CHECKPOINT if (Path(CHECKPOINT) / "preprocessor_config.json").exists() else BASE_MODEL
processor = AutoProcessor.from_pretrained(processor_path)
# processor.image_processor.min_pixels = 256 * 256
# processor.image_processor.max_pixels = 1024 * 1024

print("[INFO] Model loaded.\n")

print("[INFO] Loading dataset initiacms/XLRS-Bench-lite ...")
dataset = load_dataset("initiacms/XLRS-Bench-lite", split="train", streaming=False)
print(len(dataset))


def extract_answer(text: str) -> str:
    text = text.strip()
    if text.upper() in ("A", "B", "C", "D"):
        return text.upper()
    match = re.match(r"^([A-Da-d])[.\s:\n]", text)
    if match:
        return match.group(1).upper()
    match = re.search(r"\b([A-D])\b", text)
    if match:
        return match.group(1).upper()
    return "N/A"


def extract_multi_answers(text: str) -> set:
    text = text.strip().upper()
    letters = set(re.findall(r'\b([A-D])\b', text))
    if not letters:
        letters = set(c for c in text if c in "ABCD")
    return letters


def parse_gt_multi(gt_str: str) -> set:
    return set(re.findall(r'[A-D]', gt_str.strip().upper()))


def parse_options(options_list: list) -> str:
    return "\n".join(options_list)


results = []

for idx, sample in enumerate(dataset):
    print(f"[{idx+1}] index={sample['index']} | {sample['category']}", end=" ... ", flush=True)

    question     = sample["question"]
    options_list = sample["multi-choice options"]
    category     = sample["category"]
    image_path   = sample["path"]
    is_multi     = (category == "Land use classification/Overall Land use classification")

    if is_multi:
        gt_set       = parse_gt_multi(sample["answer"])
        ground_truth = sample["answer"].upper()
    else:
        ground_truth = sample["answer"].upper()

    options_text = parse_options(options_list)

    if is_multi:
        prompt_text = (
            f"{question}\n"
            f"The choices are listed below:\n"
            f"{options_text}\n"
            "This is a MULTIPLE-CHOICE question — you may select more than one answer.\n"
            "Please respond with all correct letters.\n"
            "The answer is:"
        )
    else:
        prompt_text = (
            f"{question}\n"
            f"The choices are listed below:\n"
            f"{options_text}\n"
            "Select the answer for the multiple-choice question based on the image. "
            "Only respond with the letter corresponding to the correct answer.\n"
            "The answer is:"
        )

    try:
        pil_image = sample["image"][0].convert("RGB")
    except Exception as e:
        print(f"SKIP (image error: {e})")
        results.append({
            "index": sample["index"], "path": image_path,
            "category": category, "question": question,
            "ground_truth": ground_truth,
            "prediction": "ERROR", "extracted_answer": "ERROR",
            "correct": False, "elapsed_sec": 0.0, "error": str(e),
        })
        continue

    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt_text},
        ]
    }]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=text,
        images=[pil_image],
        return_tensors="pt",
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]

    try:
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,do_sample=False,temperature=0.0,)
        elapsed = time.perf_counter() - t0

        new_tokens = output_ids[0][input_len:]
        prediction = processor.decode(new_tokens, skip_special_tokens=True)

        if is_multi:
            pred_set  = extract_multi_answers(prediction)
            jaccard   = len(gt_set & pred_set) / len(gt_set | pred_set) if (gt_set | pred_set) else 1.0
            correct   = (pred_set == gt_set)
            extracted = ",".join(sorted(pred_set))
            print(f"GT={sorted(gt_set)}  Pred={sorted(pred_set)}  {'✓' if correct else f'J={jaccard:.2f}'}  {elapsed:.1f}s")
        else:
            extracted = extract_answer(prediction)
            correct   = (extracted == ground_truth)
            print(f"GT={ground_truth}  Pred={extracted}  {'✓' if correct else '✗'}  {elapsed:.1f}s")

    except Exception as e:
        elapsed = 0.0
        prediction, extracted, correct = "ERROR", "ERROR", False
        print(f"ERROR ({e})")

    results.append({
        "index": sample["index"],
        "path": image_path,
        "category": category,
        "question": question,
        "options": options_list,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "extracted_answer": extracted,
        "correct": correct,
        "elapsed_sec": round(elapsed, 3),
    })

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

total         = len(results)
correct_count = sum(1 for r in results if r.get("correct", False))
avg_time      = sum(r["elapsed_sec"] for r in results) / total if total > 0 else 0

cat_stats = defaultdict(lambda: {"total": 0, "correct": 0})
for r in results:
    cat = r.get("category", "unknown")
    cat_stats[cat]["total"] += 1
    if r.get("correct"):
        cat_stats[cat]["correct"] += 1

print("\n" + "=" * 60)
print(f"  Total:    {total}")
print(f"  Correct:  {correct_count}")
print(f"  Accuracy: {correct_count/total*100:.2f}%" if total > 0 else "  Accuracy: N/A")
print(f"  Avg time: {avg_time:.2f}s per sample")
print("-" * 60)
for cat, stat in sorted(cat_stats.items()):
    acc = stat["correct"] / stat["total"] * 100 if stat["total"] > 0 else 0
    print(f"  {cat:<55} {stat['correct']}/{stat['total']}  ({acc:.1f}%)")
print("=" * 60)
print(f"\n[INFO] Results saved to: {OUTPUT_JSON}")
