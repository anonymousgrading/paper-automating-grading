"""
Grade Exam 4 with Phase 4 API models (GPT-5.2, Gemini-3.1-Pro, DeepSeek-V3.2).
Same prompt + temperature as Phase 4. Compares directly with Qwen baseline.

Usage:
    python scripts/grade_exam4.py                    # all 3 models
    python scripts/grade_exam4.py --model gpt-5.2    # single model
    python scripts/grade_exam4.py --pilot             # 5 records only
    python scripts/grade_exam4.py --resume            # resume from checkpoint
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

from grading_providers import call_grading_model, GradingAPIError


def load_config():
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_prompt(question_text, max_score, student_answer):
    """Build grading prompt — same template as Phase 4."""
    prompt_path = ROOT_DIR / "prompts" / "grading_prompt.md"
    with open(prompt_path, "r", encoding="utf-8") as f:
        template = f.read()
    prompt = template.replace("{question_text}", question_text)
    prompt = prompt.replace("{max_score}", str(max_score))
    prompt = prompt.replace("{student_answer}", student_answer)
    return prompt


def parse_score(raw_text, max_score):
    """Parse total_score from model response."""
    import re
    text = raw_text.strip()

    # Strip markdown fencing
    if text.startswith("```"):
        lines = text.split("\n")
        end_idx = len(lines) - 1
        while end_idx > 0 and not lines[end_idx].strip().startswith("```"):
            end_idx -= 1
        text = "\n".join(lines[1:end_idx]).strip()

    try:
        score = float(json.loads(text)["total_score"])
        return max(0.0, min(score, max_score))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass

    match = re.search(r'"total_score"\s*:\s*(\d+\.?\d*)', text)
    if match:
        score = float(match.group(1))
        return max(0.0, min(score, max_score))

    return None


def main():
    parser = argparse.ArgumentParser(description="Grade Exam 4 with API models")
    parser.add_argument("--model", default=None, help="Single model (e.g., gpt-5.2)")
    parser.add_argument("--pilot", action="store_true", help="Only 5 records")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    args = parser.parse_args()

    cfg = load_config()
    grading_cfg = cfg["grading"]

    # Setup logging
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_dir / f"grade_exam4_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("grading")

    # Load Exam 4 data
    exam4_path = ROOT_DIR / "Data" / "processed" / "test" / "processed_exam4.json"
    with open(exam4_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Filter out records with None instructor_score
    records = [r for r in records if r["instructor_score"] is not None]
    log.info(f"Exam 4: {len(records)} records (after filtering None scores)")

    if args.pilot:
        records = records[:5]
        log.info(f"Pilot mode: {len(records)} records")

    # Select models
    models = grading_cfg["models"]
    if args.model:
        models = [m for m in models if m["name"] == args.model]
        if not models:
            log.error(f"Model '{args.model}' not found")
            sys.exit(1)

    out_dir = ROOT_DIR / "Data" / "grading" / "exam4"
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Grading Exam 4 — Direct Comparison with Qwen Baseline")
    log.info(f"  Records: {len(records)}")
    log.info(f"  Models: {[m['name'] for m in models]}")
    log.info(f"  Temperature: {grading_cfg['temperature']}")
    log.info("=" * 60)

    for model_cfg in models:
        model_name = model_cfg["name"]
        provider = model_cfg["provider"]
        safe_name = model_name.replace("/", "_").replace(".", "-")

        # Checkpoint
        ckpt_file = out_dir / f".ckpt_{safe_name}.json"
        graded = []
        done_ids = set()
        if args.resume and ckpt_file.exists():
            with open(ckpt_file, "r", encoding="utf-8") as f:
                graded = json.load(f)
            done_ids = {(r["question_id"], r["student_id"]) for r in graded}
            log.info(f"  Resumed: {len(graded)} records from checkpoint")

        log.info(f"\n--- {provider}/{model_name} ---")

        success = len(graded)
        fail = 0

        for i, record in enumerate(records):
            rid = (record["question_id"], record["student_id"])
            if rid in done_ids:
                continue

            prompt = build_prompt(
                record["question_text"],
                record["max_score"],
                record["student_answer"],
            )

            try:
                raw = call_grading_model(
                    provider=provider,
                    model=model_name,
                    prompt=prompt,
                    temperature=grading_cfg["temperature"],
                    max_tokens=grading_cfg["max_tokens"],
                    retry_attempts=grading_cfg["retry_attempts"],
                    retry_delay=grading_cfg["retry_delay"],
                )
            except GradingAPIError as e:
                log.error(f"  [{i+1}/{len(records)}] {rid} API error: {e}")
                fail += 1
                graded.append({
                    "question_id": record["question_id"],
                    "student_id": record["student_id"],
                    "max_score": record["max_score"],
                    "instructor_score": record["instructor_score"],
                    "model": model_name,
                    "model_score": None,
                    "raw_response": str(e),
                    "parse_error": True,
                })
                continue

            score = parse_score(raw, record["max_score"])

            if score is None:
                fail += 1
                log.warning(f"  [{i+1}] {rid} parse fail: {raw[:80]}")
            else:
                success += 1

            graded.append({
                "question_id": record["question_id"],
                "student_id": record["student_id"],
                "max_score": record["max_score"],
                "instructor_score": record["instructor_score"],
                "model": model_name,
                "model_score": score,
                "raw_response": raw,
                "parse_error": score is None,
            })

            done = len(graded)
            if done % 10 == 0 or done == len(records):
                log.info(f"  [{provider}/{model_name}] {done}/{len(records)} (ok={success}, fail={fail})")

            # Checkpoint every 25
            if done % 25 == 0:
                with open(ckpt_file, "w", encoding="utf-8") as f:
                    json.dump(graded, f, ensure_ascii=False, indent=2)

            time.sleep(grading_cfg["rate_limit_delay"])

        # Save final
        out_file = out_dir / f"exam4_grades_{safe_name}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(graded, f, ensure_ascii=False, indent=2)
        log.info(f"  Saved: {out_file} ({success} ok, {fail} fail)")

        # Quick metrics
        import numpy as np
        valid = [(r["instructor_score"], r["model_score"]) for r in graded if r["model_score"] is not None]
        if valid:
            exp = np.array([v[0] for v in valid])
            pred = np.array([v[1] for v in valid])
            mae = np.mean(np.abs(exp - pred))
            exact = np.mean(exp == pred) * 100
            within_05 = np.mean(np.abs(exp - pred) <= 0.5) * 100
            within_10 = np.mean(np.abs(exp - pred) <= 1.0) * 100
            log.info(f"  MAE: {mae:.4f}, Exact: {exact:.1f}%, +-0.5: {within_05:.1f}%, +-1.0: {within_10:.1f}%")

    log.info("\n" + "=" * 60)
    log.info("Done! Compare results in Data/grading/exam4/")


if __name__ == "__main__":
    main()
