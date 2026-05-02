"""
Normalize fine-tuning data: convert absolute scores to 0-1 proportions.
=======================================================================
Problem: Training data (Exams 1-3) has max_score = 1,2,3,4,6
         Test data (Exam 4) has max_score = 2,3,5
         → Distribution mismatch prevents fine-tuning transfer.

Solution: Normalize all scores to 0.0-1.0 proportion (score / max_score).
         Model learns QUALITY (0-100%) not absolute scores.
         At inference: multiply model output by max_score to get actual score.

Input:  Data/finetune/exp_A_train.jsonl  (original, untouched)
Output: Data/finetune/normalized/exp_A_train.jsonl  (new normalized files)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "Data" / "finetune"
OUTPUT_DIR = ROOT / "Data" / "finetune" / "normalized"

# Old prompt (in the original data)
OLD_INSTRUCTIONS = "Grade this answer on a scale from 0 to {max_score}."
# New prompt (normalized)
NEW_INSTRUCTIONS = "Grade this answer as a proportion from 0.0 to 1.0, where 0.0 means no credit and 1.0 means full credit."

# Also update the response format instruction
OLD_JSON_LINE = 'Return ONLY a JSON object: {"total_score": <number>}'
NEW_JSON_LINE = 'Return ONLY a JSON object: {"total_score": <proportion between 0.0 and 1.0>}'


def extract_max_score(instruction_text):
    """Extract max_score from the instruction prompt."""
    match = re.search(r"## Maximum Score\n(\d+\.?\d*)", instruction_text)
    if match:
        return float(match.group(1))
    raise ValueError(f"Could not find max_score in instruction:\n{instruction_text[:200]}")


def normalize_record(record):
    """Convert a single record to normalized 0-1 scoring."""
    instruction = record["instruction"]
    output = record["output"]

    # Extract max_score
    max_score = extract_max_score(instruction)

    # Normalize the output score
    original_score = json.loads(output)["total_score"]
    normalized_score = round(original_score / max_score, 4) if max_score > 0 else 0.0
    normalized_score = max(0.0, min(1.0, normalized_score))  # clamp to [0, 1]

    # Update instruction: replace grading scale instruction
    new_instruction = instruction.replace(
        f"Grade this answer on a scale from 0 to {max_score}.",
        NEW_INSTRUCTIONS,
    )
    # Also handle integer max_score format (e.g., "0 to 2" vs "0 to 2.0")
    new_instruction = new_instruction.replace(
        f"Grade this answer on a scale from 0 to {int(max_score)}.",
        NEW_INSTRUCTIONS,
    )
    # Update JSON format instruction
    new_instruction = new_instruction.replace(OLD_JSON_LINE, NEW_JSON_LINE)

    new_output = json.dumps({"total_score": normalized_score})

    return {
        "instruction": new_instruction,
        "output": new_output,
        "_max_score": max_score,
        "_original_score": original_score,
    }


def process_file(input_path, output_path):
    """Read JSONL, normalize, write to new file."""
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))

    normalized = []
    for i, r in enumerate(records):
        try:
            nr = normalize_record(r)
            normalized.append(nr)
        except ValueError as e:
            print(f"  ERROR at record {i}: {e}")
            sys.exit(1)

    # Write normalized (without internal metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for nr in normalized:
            clean = {k: v for k, v in nr.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    # Stats
    orig_scores = [nr["_original_score"] for nr in normalized]
    norm_scores = [json.loads(nr["output"])["total_score"] for nr in normalized]
    max_scores = [nr["_max_score"] for nr in normalized]

    print(f"  {input_path.name} -> {output_path.name}")
    print(f"    Records: {len(normalized)}")
    print(f"    Original scores: mean={sum(orig_scores)/len(orig_scores):.3f}")
    print(f"    Normalized scores: mean={sum(norm_scores)/len(norm_scores):.3f}")
    print(f"    Max scores: {sorted(set(max_scores))}")


def main():
    print("=" * 60)
    print("  Score Normalization: Absolute -> Proportion (0-1)")
    print("=" * 60)

    # Files to normalize
    files = [
        "exp_A_train.jsonl",
        "exp_A_val.jsonl",
        "exp_B_train.jsonl",
        "exp_B_val.jsonl",
        "exp_C_train.jsonl",
        "exp_C_val.jsonl",
        "test.jsonl",
    ]

    for fname in files:
        input_path = INPUT_DIR / fname
        output_path = OUTPUT_DIR / fname
        if not input_path.exists():
            print(f"  SKIP: {fname} (not found)")
            continue
        process_file(input_path, output_path)

    # Verify: show first record before/after
    print("\n" + "=" * 60)
    print("  VERIFICATION: First train record")
    print("=" * 60)

    orig = json.loads(open(INPUT_DIR / "exp_A_train.jsonl", encoding="utf-8").readline())
    norm = json.loads(open(OUTPUT_DIR / "exp_A_train.jsonl", encoding="utf-8").readline())

    print(f"\n  ORIGINAL output: {orig['output']}")
    print(f"  NORMALIZED output: {norm['output']}")
    print(f"\n  ORIGINAL instruction (last 150 chars):")
    print(f"    ...{orig['instruction'][-150:]}")
    print(f"\n  NORMALIZED instruction (last 150 chars):")
    print(f"    ...{norm['instruction'][-150:]}")

    # Verify test file
    print("\n" + "=" * 60)
    print("  VERIFICATION: First test record")
    print("=" * 60)
    orig_t = json.loads(open(INPUT_DIR / "test.jsonl", encoding="utf-8").readline())
    norm_t = json.loads(open(OUTPUT_DIR / "test.jsonl", encoding="utf-8").readline())
    print(f"  ORIGINAL output: {orig_t['output']}")
    print(f"  NORMALIZED output: {norm_t['output']}")

    print("\n" + "=" * 60)
    print("  DONE! Normalized files in: Data/finetune/normalized/")
    print("  Original files UNTOUCHED in: Data/finetune/")
    print("=" * 60)


if __name__ == "__main__":
    main()
