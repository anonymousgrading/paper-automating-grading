#!/usr/bin/env python3
"""
Phase 5 — Data Preparation for Fine-Tuning
==========================================
Converts real student data and synthetic graded data into instruction-tuning
format (JSONL) for QLoRA fine-tuning of Qwen2.5-Coder-7B-Instruct.

Three experimental splits:
  Exp A: Real + Synthetic B  (ablation: full data)
  Exp B: Real Exam 1-3 only  (ablation: real data only)
  Exp C: Synthetic B only    (ablation: synthetic data only)

Test set: Exam 4 (255 records) — NEVER included in any train/val split.

Usage:
    python scripts/prepare_finetune_data.py
"""

import json
import os
import sys
import random
from collections import defaultdict
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─── Configuration ─────────────────────────────────────────────────────
SEED = 42
VAL_RATIO = 0.10  # 10% for validation

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input paths
REAL_EXAM_FILES = [
    PROJECT_ROOT / "Data" / "processed" / f"processed_exam{i}.json"
    for i in [1, 2, 3]
]
SYNTHETIC_B_FILE = PROJECT_ROOT / "Data" / "grading" / "grades_B_final_complete.json"
TEST_FILE = PROJECT_ROOT / "Data" / "processed" / "test" / "processed_exam4.json"

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "Data" / "finetune"

# Prompt template (matches Phase 4 NO_RUBRIC prompt exactly)
PROMPT_TEMPLATE = """You are grading a student's Kotlin exam answer.

## Question
{question_text}

## Maximum Score
{max_score}

## Student Answer
{student_answer}

## Instructions
Grade this answer on a scale from 0 to {max_score}.
Return ONLY a JSON object: {{"total_score": <number>}}
No explanation. No markdown. No extra text."""


def load_json(path):
    """Load a JSON file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_question_text_lookup(real_data):
    """Build question_id → question_text mapping from real exam data."""
    lookup = {}
    for record in real_data:
        qid = record["question_id"]
        if qid not in lookup:
            lookup[qid] = record["question_text"]
    return lookup


def format_instruction_record(question_text, student_answer, max_score, score):
    """Convert a single record to instruction-tuning format."""
    instruction = PROMPT_TEMPLATE.format(
        question_text=question_text,
        max_score=max_score,
        student_answer=student_answer,
    )
    output = json.dumps({"total_score": score})
    return {"instruction": instruction, "output": output}


def convert_real_data(real_records):
    """Convert real student records to instruction-tuning format."""
    converted = []
    skipped = 0
    for r in real_records:
        # Skip records with missing instructor scores
        if r["instructor_score"] is None:
            skipped += 1
            continue
        record = format_instruction_record(
            question_text=r["question_text"],
            student_answer=r["student_answer"],
            max_score=r["max_score"],
            score=r["instructor_score"],
        )
        record["_question_id"] = r["question_id"]
        record["_source"] = "real"
        converted.append(record)
    if skipped:
        print(f"  Skipped {skipped} records with missing instructor_score")
    return converted


def convert_synthetic_data(synthetic_records, question_lookup):
    """Convert synthetic graded records to instruction-tuning format."""
    converted = []
    missing_questions = set()
    for r in synthetic_records:
        qid = r["question_id"]
        if qid not in question_lookup:
            missing_questions.add(qid)
            continue
        record = format_instruction_record(
            question_text=question_lookup[qid],
            student_answer=r["synthetic_answer"],
            max_score=r["max_score"],
            score=r["final_score"],
        )
        record["_question_id"] = qid
        record["_source"] = "synthetic_B"
        converted.append(record)
    if missing_questions:
        print(f"  [!] WARNING: {len(missing_questions)} question_ids not found in lookup: {missing_questions}")
    return converted


def stratified_split(records, val_ratio, seed):
    """
    Split records into train/val sets, stratified by question_id.
    Ensures each question is represented in both splits.
    """
    rng = random.Random(seed)

    # Group by question_id
    by_question = defaultdict(list)
    for r in records:
        by_question[r["_question_id"]].append(r)

    train, val = [], []
    for qid in sorted(by_question.keys()):
        q_records = by_question[qid]
        rng.shuffle(q_records)
        n_val = max(1, int(len(q_records) * val_ratio))
        val.extend(q_records[:n_val])
        train.extend(q_records[n_val:])

    # Final shuffle
    rng.shuffle(train)
    rng.shuffle(val)

    return train, val


def write_jsonl(records, path):
    """Write records to JSONL file (without internal metadata keys)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            # Remove internal metadata keys before writing
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def validate_no_leakage(train_records, val_records, test_records, experiment_name):
    """Verify no Exam 4 question_ids appear in train/val."""
    test_qids = {r.get("_question_id", "") for r in test_records}
    train_qids = {r.get("_question_id", "") for r in train_records}
    val_qids = {r.get("_question_id", "") for r in val_records}

    # Exam 4 questions should NEVER be in train/val
    train_leak = train_qids & test_qids
    val_leak = val_qids & test_qids

    if train_leak or val_leak:
        print(f"  [FAIL] DATA LEAKAGE in {experiment_name}!")
        if train_leak:
            print(f"     Train leaks: {train_leak}")
        if val_leak:
            print(f"     Val leaks: {val_leak}")
        return False
    else:
        print(f"  [OK] No data leakage in {experiment_name}")
        return True


def print_stats(name, train, val):
    """Print statistics for an experiment split."""
    print(f"\n{'─' * 50}")
    print(f"  Experiment {name}")
    print(f"{'─' * 50}")
    print(f"  Train: {len(train)} records")
    print(f"  Val:   {len(val)} records")
    print(f"  Total: {len(train) + len(val)} records")

    # Source distribution
    sources = defaultdict(int)
    for r in train + val:
        sources[r.get("_source", "unknown")] += 1
    print(f"  Sources: {dict(sources)}")

    # Question distribution
    q_counts = defaultdict(int)
    for r in train:
        q_counts[r["_question_id"]] += 1
    print(f"  Unique questions in train: {len(q_counts)}")

    # Score statistics
    scores = []
    for r in train + val:
        try:
            s = json.loads(r["output"])["total_score"]
            scores.append(s)
        except (json.JSONDecodeError, KeyError):
            pass
    if scores:
        print(f"  Score range: [{min(scores):.2f}, {max(scores):.2f}]")
        print(f"  Score mean:  {sum(scores)/len(scores):.3f}")


def main():
    print("=" * 60)
    print("  Phase 5 — Data Preparation for Fine-Tuning")
    print("=" * 60)

    # ─── Load Data ──────────────────────────────────────────
    print("\n[1/6] Loading data...")

    # Load real exam data (Exam 1, 2, 3)
    real_data = []
    for f in REAL_EXAM_FILES:
        records = load_json(f)
        real_data.extend(records)
        print(f"  Loaded {len(records)} records from {f.name}")
    print(f"  Total real records: {len(real_data)}")

    # Load synthetic data B
    synthetic_data = load_json(SYNTHETIC_B_FILE)
    print(f"  Loaded {len(synthetic_data)} synthetic records from {SYNTHETIC_B_FILE.name}")

    # Load test data (Exam 4)
    test_raw = load_json(TEST_FILE)
    print(f"  Loaded {len(test_raw)} test records from {TEST_FILE.name}")

    # ─── Build Question Text Lookup ────────────────────────
    print("\n[2/6] Building question_text lookup...")
    question_lookup = build_question_text_lookup(real_data)
    print(f"  Found {len(question_lookup)} unique question texts")

    # Verify all synthetic question_ids are covered
    synthetic_qids = set(r["question_id"] for r in synthetic_data)
    missing = synthetic_qids - set(question_lookup.keys())
    if missing:
        print(f"  [!] WARNING: {len(missing)} synthetic question_ids not in lookup: {missing}")
    else:
        print(f"  [OK] All {len(synthetic_qids)} synthetic question_ids found in lookup")

    # ─── Convert to Instruction Format ─────────────────────
    print("\n[3/6] Converting to instruction-tuning format...")

    real_converted = convert_real_data(real_data)
    print(f"  Real -> {len(real_converted)} instruction records")

    synthetic_converted = convert_synthetic_data(synthetic_data, question_lookup)
    print(f"  Synthetic B -> {len(synthetic_converted)} instruction records")

    test_converted = convert_real_data(test_raw)
    print(f"  Test (Exam 4) -> {len(test_converted)} instruction records")

    # ─── Create Experimental Splits ────────────────────────
    print("\n[4/6] Creating experimental splits (seed={}, val_ratio={})...".format(SEED, VAL_RATIO))

    # Experiment A: Real + Synthetic B
    exp_a_all = real_converted + synthetic_converted
    exp_a_train, exp_a_val = stratified_split(exp_a_all, VAL_RATIO, SEED)

    # Experiment B: Real only
    exp_b_train, exp_b_val = stratified_split(real_converted, VAL_RATIO, SEED)

    # Experiment C: Synthetic B only
    exp_c_train, exp_c_val = stratified_split(synthetic_converted, VAL_RATIO, SEED)

    # ─── Print Statistics ──────────────────────────────────
    print_stats("A (Real + Synthetic)", exp_a_train, exp_a_val)
    print_stats("B (Real only)", exp_b_train, exp_b_val)
    print_stats("C (Synthetic only)", exp_c_train, exp_c_val)

    print(f"\n{'─' * 50}")
    print(f"  Test Set (Exam 4)")
    print(f"{'─' * 50}")
    print(f"  Records: {len(test_converted)}")
    test_qids = set(r["_question_id"] for r in test_converted)
    print(f"  Unique questions: {len(test_qids)}")

    # ─── Data Leakage Check ────────────────────────────────
    print("\n[5/6] Data leakage check...")
    all_ok = True
    all_ok &= validate_no_leakage(exp_a_train, exp_a_val, test_converted, "A")
    all_ok &= validate_no_leakage(exp_b_train, exp_b_val, test_converted, "B")
    all_ok &= validate_no_leakage(exp_c_train, exp_c_val, test_converted, "C")

    if not all_ok:
        print("\n[FAIL] DATA LEAKAGE DETECTED -- aborting file write!")
        return

    # ─── Write Output Files ────────────────────────────────
    print(f"\n[6/6] Writing output files to {OUTPUT_DIR}/...")

    write_jsonl(exp_a_train, OUTPUT_DIR / "exp_A_train.jsonl")
    write_jsonl(exp_a_val,   OUTPUT_DIR / "exp_A_val.jsonl")
    write_jsonl(exp_b_train, OUTPUT_DIR / "exp_B_train.jsonl")
    write_jsonl(exp_b_val,   OUTPUT_DIR / "exp_B_val.jsonl")
    write_jsonl(exp_c_train, OUTPUT_DIR / "exp_C_train.jsonl")
    write_jsonl(exp_c_val,   OUTPUT_DIR / "exp_C_val.jsonl")
    write_jsonl(test_converted, OUTPUT_DIR / "test.jsonl")

    # ─── Final Validation ──────────────────────────────────
    print("\nFinal validation...")
    files_to_check = [
        ("exp_A_train.jsonl", len(exp_a_train)),
        ("exp_A_val.jsonl",   len(exp_a_val)),
        ("exp_B_train.jsonl", len(exp_b_train)),
        ("exp_B_val.jsonl",   len(exp_b_val)),
        ("exp_C_train.jsonl", len(exp_c_train)),
        ("exp_C_val.jsonl",   len(exp_c_val)),
        ("test.jsonl",        len(test_converted)),
    ]

    for filename, expected_count in files_to_check:
        filepath = OUTPUT_DIR / filename
        if filepath.exists():
            with open(filepath, "r", encoding="utf-8") as f:
                actual = sum(1 for _ in f)
            status = "[OK]" if actual == expected_count else "[FAIL]"
            print(f"  {status} {filename}: {actual} records (expected {expected_count})")
        else:
            print(f"  [FAIL] {filename}: FILE NOT FOUND")

    # Validate record format (spot check first record)
    sample_file = OUTPUT_DIR / "exp_A_train.jsonl"
    with open(sample_file, "r", encoding="utf-8") as f:
        sample = json.loads(f.readline())
    assert "instruction" in sample, "Missing 'instruction' key"
    assert "output" in sample, "Missing 'output' key"
    output_parsed = json.loads(sample["output"])
    assert "total_score" in output_parsed, "Missing 'total_score' in output"
    print(f"\n  [OK] Record format validation passed")

    # Print sample record
    print(f"\n{'─' * 50}")
    print("  Sample Record (exp_A_train, first record):")
    print(f"{'─' * 50}")
    print(f"  instruction: {sample['instruction'][:200]}...")
    print(f"  output: {sample['output']}")

    print(f"\n{'=' * 60}")
    print("  [OK] Data preparation complete!")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
