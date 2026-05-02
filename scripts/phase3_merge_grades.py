"""
Merge per-model grading files into a single combined grades file.
=================================================================
After running grade_synthetic.py (which now saves one file per model),
use this script to combine all per-model files into the final
grades_{dataset}_raw.json.

Usage:
    python scripts/merge_grades.py --dataset C
    python scripts/merge_grades.py --dataset B
    python scripts/merge_grades.py --dataset C --models gpt-5-2 deepseek-chat gemini-3-1-pro-preview
"""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def safe_model_name(model: str) -> str:
    """Convert model name to filesystem-safe string (must match grade_synthetic.py)."""
    return model.replace("/", "_").replace(".", "-").replace(":", "_")


def main():
    parser = argparse.ArgumentParser(description="Merge per-model grading files")
    parser.add_argument("--dataset", required=True, choices=["B", "C"],
                        help="Dataset label (B or C)")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Specific model names to merge. If omitted, "
                             "auto-discovers all grades_{dataset}_raw_*.json files.")
    args = parser.parse_args()

    grading_dir = ROOT_DIR / "data" / "grading"

    # Discover per-model files
    if args.models:
        per_model_files = []
        for m in args.models:
            safe = safe_model_name(m)
            f = grading_dir / f"grades_{args.dataset}_raw_{safe}.json"
            if not f.exists():
                print(f"ERROR: File not found: {f}")
                sys.exit(1)
            per_model_files.append((m, f))
    else:
        # Auto-discover
        pattern = f"grades_{args.dataset}_raw_*.json"
        found = sorted(grading_dir.glob(pattern))
        if not found:
            print(f"ERROR: No per-model files matching '{pattern}' in {grading_dir}")
            sys.exit(1)
        per_model_files = []
        for f in found:
            # Extract model name from filename:  grades_C_raw_<model_safe>.json
            prefix = f"grades_{args.dataset}_raw_"
            model_safe = f.stem[len(prefix):]
            per_model_files.append((model_safe, f))

    print(f"Merging {len(per_model_files)} model file(s) for dataset {args.dataset}:")
    for name, path in per_model_files:
        print(f"  - {name}: {path.name}")

    # Merge: answer_hash → combined record
    merged = {}

    for model_label, filepath in per_model_files:
        with open(filepath, "r", encoding="utf-8") as f:
            records = json.load(f)

        for record in records:
            ans_h = record["answer_hash"]
            if ans_h not in merged:
                merged[ans_h] = {
                    "question_id": record["question_id"],
                    "exam": record["exam"],
                    "max_score": record["max_score"],
                    "synthetic_answer": record["synthetic_answer"],
                    "answer_hash": ans_h,
                    "grades": {},
                }

            # Merge this model's grades into the combined record
            for model_name, grade_data in record.get("grades", {}).items():
                merged[ans_h]["grades"][model_name] = grade_data

    output = list(merged.values())
    out_file = grading_dir / f"grades_{args.dataset}_raw.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Stats
    model_names = set()
    for r in output:
        model_names.update(r["grades"].keys())

    print(f"\nMerged {len(output)} records with {len(model_names)} model(s): {sorted(model_names)}")
    print(f"Saved → {out_file}")

    # Per-model coverage
    for m in sorted(model_names):
        count = sum(1 for r in output if m in r["grades"])
        print(f"  {m}: {count}/{len(output)} answers graded")


if __name__ == "__main__":
    main()
