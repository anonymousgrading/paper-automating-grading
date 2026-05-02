"""
Phase 4 – Multi-Model Grading
==============================
Grade synthetic answers using multiple LLMs. Each model scores every answer
using the rubrics in rubrics/rubrics.json. Scores are saved per-model with
raw responses preserved.

Design constraints:
  - Prompt includes criteria but NOT reference_solution
  - Output: {"total_score": float} only
  - temperature=0.0, max_tokens≤200
  - Raw response saved before JSON parsing
  - Datasets B and C graded independently

Usage:
    python scripts/grade_synthetic.py --dataset B              # full run, all models
    python scripts/grade_synthetic.py --dataset B --model gpt-4o  # single model
    python scripts/grade_synthetic.py --dataset B --pilot       # 5 answers, exam1_q1
    python scripts/grade_synthetic.py --dataset B --resume      # resume from checkpoint
    python scripts/grade_synthetic.py --dataset B --dry-run     # validate without API calls
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

# ── setup ────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Import provider after dotenv loaded
from grading_providers import call_grading_model, GradingAPIError


def load_config() -> dict:
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict, dataset_label: str) -> logging.Logger:
    log_dir = ROOT_DIR / cfg["processing"]["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"grade_synthetic_{dataset_label}_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger("grading")
    logger.setLevel(cfg["processing"]["logging_level"])
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ── prompt construction ──────────────────────────────────────

def load_prompt_template() -> str:
    """Load the grading prompt template from prompts/grading_prompt.md."""
    path = ROOT_DIR / "prompts" / "grading_prompt.md"
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_grading_prompt(template: str, rubric: dict, student_answer: str) -> str:
    """Fill the grading prompt template with question data + student answer.
    Uses .replace() instead of .format() to avoid crashes on Kotlin { } braces.
    No-rubric prompt: criteria excluded per mini-experiment results (MAE 0.69 vs 0.77)."""
    prompt = template
    prompt = prompt.replace("{question_text}", rubric["question_text"])
    prompt = prompt.replace("{max_score}", str(rubric["max_score"]))
    prompt = prompt.replace("{student_answer}", student_answer)
    return prompt


# ── helpers ──────────────────────────────────────────────────

def answer_hash(answer: str) -> str:
    """MD5 hash of stripped answer text for record matching."""
    return hashlib.md5(answer.strip().encode("utf-8")).hexdigest()


def safe_model_name(model: str) -> str:
    """Convert model name to filesystem-safe string."""
    return model.replace("/", "_").replace(".", "-").replace(":", "_")


def parse_score_response(raw_text: str, max_score: float) -> float | None:
    """
    Parse {"total_score": X} from model response.
    Handles markdown fencing and truncated JSON (Gemini edge case).
    Returns None if parsing fails.
    """
    import re

    text = raw_text.strip()

    # Strip markdown fencing if present
    if text.startswith("```"):
        lines = text.split("\n")
        end_idx = len(lines) - 1
        while end_idx > 0 and not lines[end_idx].strip().startswith("```"):
            end_idx -= 1
        text = "\n".join(lines[1:end_idx]).strip()

    # Try standard JSON parsing first
    try:
        data = json.loads(text)
        score = float(data["total_score"])
        return max(0.0, min(score, max_score))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass

    # Fallback: regex extraction for truncated JSON (e.g. '{"total_score": 3.' or '{"total_score":2')
    match = re.search(r'"total_score"\s*:\s*(\d+\.?\d*)', text)
    if match:
        try:
            score = float(match.group(1))
            return max(0.0, min(score, max_score))
        except ValueError:
            pass

    return None


# ── checkpoint ───────────────────────────────────────────────

def checkpoint_path(out_dir: Path, dataset_label: str, model_name: str) -> Path:
    return out_dir / f".checkpoint_{dataset_label}_{safe_model_name(model_name)}.json"


def save_checkpoint(path: Path, graded_records: list, graded_hashes: set):
    """Save progress checkpoint."""
    data = {
        "graded_count": len(graded_records),
        "graded_hashes": list(graded_hashes),
        "records": graded_records,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_checkpoint(path: Path) -> tuple[list, set]:
    """Load progress from checkpoint. Returns (records, hashes)."""
    if not path.exists():
        return [], set()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["records"], set(data["graded_hashes"])


# ── main grading loop ────────────────────────────────────────

def grade_dataset_with_model(
    records: list[dict],
    rubrics_map: dict,
    model_cfg: dict,
    grading_cfg: dict,
    template: str,
    out_dir: Path,
    dataset_label: str,
    logger: logging.Logger,
    resume: bool = False,
    dry_run: bool = False,
) -> list[dict]:
    """
    Grade all records in a dataset with a single model.
    Returns list of graded records with model scores + raw responses.
    """
    model_name = model_cfg["name"]
    provider = model_cfg["provider"]
    temperature = grading_cfg["temperature"]
    max_tokens = grading_cfg["max_tokens"]
    rate_delay = grading_cfg["rate_limit_delay"]
    retry_attempts = grading_cfg["retry_attempts"]
    retry_delay = grading_cfg["retry_delay"]
    ckpt_interval = grading_cfg["checkpoint_interval"]

    ckpt_path = checkpoint_path(out_dir, dataset_label, model_name)

    # Resume from checkpoint if requested
    graded_records, graded_hashes = [], set()
    if resume:
        graded_records, graded_hashes = load_checkpoint(ckpt_path)
        if graded_records:
            logger.info(f"  Resumed from checkpoint: {len(graded_records)} records already graded")

    total = len(records)
    success_count = len(graded_records)
    fail_count = 0

    for idx, record in enumerate(records):
        qid = record["question_id"]
        ans = record["synthetic_answer"]
        ans_h = answer_hash(ans)

        # Skip if already graded (resume mode)
        if ans_h in graded_hashes:
            continue

        # Get rubric for this question
        rubric = rubrics_map.get(qid)
        if rubric is None:
            logger.error(f"  No rubric found for {qid}, skipping")
            continue

        # Build prompt
        prompt = build_grading_prompt(template, rubric, ans)

        if dry_run:
            if idx == 0:
                logger.info("=" * 40 + " DRY RUN — First prompt " + "=" * 40)
                logger.info(prompt)
                logger.info("=" * 100)
            logger.info(f"  [{idx+1}/{total}] {qid} — would grade (dry-run)")
            continue

        # Call model
        try:
            raw_response = call_grading_model(
                provider=provider,
                model=model_name,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                retry_attempts=retry_attempts,
                retry_delay=retry_delay,
            )
        except GradingAPIError as e:
            logger.error(f"  [{idx+1}/{total}] {qid} — API failed: {e}")
            fail_count += 1
            # Save raw_response as error message
            graded_records.append({
                "question_id": qid,
                "exam": record["exam"],
                "max_score": record["max_score"],
                "synthetic_answer": ans,
                "answer_hash": ans_h,
                "model": model_name,
                "total_score": None,
                "raw_response": str(e),
                "parse_error": True,
            })
            graded_hashes.add(ans_h)
            continue

        # Parse score (raw_response is saved regardless)
        score = parse_score_response(raw_response, record["max_score"])

        if score is None:
            logger.warning(f"  [{idx+1}/{total}] {qid} — parse failed, raw: {raw_response[:100]}")
            fail_count += 1
        else:
            success_count += 1

        graded_records.append({
            "question_id": qid,
            "exam": record["exam"],
            "max_score": record["max_score"],
            "synthetic_answer": ans,
            "answer_hash": ans_h,
            "model": model_name,
            "total_score": score,
            "raw_response": raw_response,
            "parse_error": score is None,
        })
        graded_hashes.add(ans_h)

        # Progress
        done = len(graded_records)
        if done % 10 == 0 or done == total:
            logger.info(
                f"  [{provider}/{model_name}] {done}/{total} "
                f"(success={success_count}, fail={fail_count})"
            )

        # Checkpoint
        if done % ckpt_interval == 0:
            save_checkpoint(ckpt_path, graded_records, graded_hashes)
            logger.info(f"  Checkpoint saved ({done} records)")

        # Rate limiting
        time.sleep(rate_delay)

    if not dry_run:
        logger.info(
            f"  [{provider}/{model_name}] Complete: {success_count} graded, "
            f"{fail_count} failed out of {total}"
        )

    return graded_records


# ── main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 4 — Multi-Model Grading")
    parser.add_argument("--dataset", required=True, choices=["B", "C"],
                        help="Dataset to grade (B or C)")
    parser.add_argument("--model", default=None,
                        help="Grade with a specific model only (e.g., gpt-4o)")
    parser.add_argument("--pilot", action="store_true",
                        help="Pilot mode: grade only pilot_count answers from pilot_question")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate setup without making API calls")
    args = parser.parse_args()

    cfg = load_config()
    grading_cfg = cfg["grading"]
    logger = setup_logging(cfg, args.dataset)

    logger.info("=" * 60)
    logger.info("Phase 4 – Multi-Model Grading")
    logger.info(f"  Dataset: {args.dataset}")
    logger.info(f"  Temperature: {grading_cfg['temperature']}")
    logger.info(f"  Max tokens: {grading_cfg['max_tokens']}")
    logger.info(f"  Mode: {'PILOT' if args.pilot else 'DRY-RUN' if args.dry_run else 'FULL'}")
    logger.info("=" * 60)

    # Load dataset
    ds_cfg = next(d for d in grading_cfg["datasets"] if d["label"] == args.dataset)
    ds_path = ROOT_DIR / ds_cfg["path"]
    with open(ds_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    logger.info(f"  Loaded {len(records)} records from {ds_path.name}")

    # Load rubrics (map by question_id)
    rubrics_path = ROOT_DIR / cfg["rubrics"]["output_file"]
    with open(rubrics_path, "r", encoding="utf-8") as f:
        rubrics_list = json.load(f)
    rubrics_map = {r["question_id"]: r for r in rubrics_list}
    logger.info(f"  Loaded {len(rubrics_map)} rubrics")

    # Exam 4 guard
    exam4 = [r for r in records if r.get("exam") == 4]
    assert len(exam4) == 0, "ABORT: Exam 4 records detected in dataset!"

    # Pilot filter
    if args.pilot:
        pilot_qid = grading_cfg["pilot_question"]
        pilot_count = grading_cfg["pilot_count"]
        records = [r for r in records if r["question_id"] == pilot_qid][:pilot_count]
        logger.info(f"  Pilot: {len(records)} answers for {pilot_qid}")

    # Load prompt template
    template = load_prompt_template()

    # Select models
    models = grading_cfg["models"]
    if args.model:
        models = [m for m in models if m["name"] == args.model]
        if not models:
            logger.error(f"Model '{args.model}' not found in config. Available: "
                         f"{[m['name'] for m in grading_cfg['models']]}")
            sys.exit(1)

    logger.info(f"  Models: {[m['name'] for m in models]}")

    # Output directory
    out_dir = ROOT_DIR / grading_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Grade with each model
    all_model_results = {}
    for model_cfg in models:
        model_name = model_cfg["name"]
        logger.info("-" * 60)
        logger.info(f"Grading with {model_cfg['provider']}/{model_name}...")

        graded = grade_dataset_with_model(
            records=records,
            rubrics_map=rubrics_map,
            model_cfg=model_cfg,
            grading_cfg=grading_cfg,
            template=template,
            out_dir=out_dir,
            dataset_label=args.dataset,
            logger=logger,
            resume=args.resume,
            dry_run=args.dry_run,
        )
        all_model_results[model_name] = graded

    if args.dry_run:
        logger.info("Dry-run complete. No API calls made.")
        return

    # Save each model's grades as a SEPARATE file (no overwriting risk)
    from collections import Counter

    for model_name, graded in all_model_results.items():
        # Build per-model merged output: answer_hash → record with this model's grade
        merged = {}
        for record in records:
            ans_h = answer_hash(record["synthetic_answer"])
            if ans_h not in merged:
                merged[ans_h] = {
                    "question_id": record["question_id"],
                    "exam": record["exam"],
                    "max_score": record["max_score"],
                    "synthetic_answer": record["synthetic_answer"],
                    "answer_hash": ans_h,
                    "grades": {},
                }

        for g in graded:
            ans_h = g["answer_hash"]
            if ans_h in merged:
                merged[ans_h]["grades"][model_name] = {
                    "total_score": g["total_score"],
                    "raw_response": g["raw_response"],
                    "parse_error": g.get("parse_error", False),
                }

        raw_output = list(merged.values())
        model_safe = safe_model_name(model_name)
        raw_file = out_dir / f"grades_{args.dataset}_raw_{model_safe}.json"
        with open(raw_file, "w", encoding="utf-8") as f:
            json.dump(raw_output, f, ensure_ascii=False, indent=2)

        logger.info("-" * 60)
        logger.info(f"Saved {len(raw_output)} graded records → {raw_file}")

        # Stats
        per_q = Counter(r["question_id"] for r in raw_output)
        logger.info(f"Per-question counts: {dict(per_q)}")

        parse_errors = sum(
            1 for r in raw_output
            for g in r["grades"].values()
            if g.get("parse_error")
        )
        logger.info(f"Parse errors: {parse_errors}")

    # NOTE: Checkpoints are kept so data can be recovered if needed.
    # Use 'merge_grades.py' to combine per-model files into one.
    logger.info("Grading complete. Run merge_grades.py to combine model files.")


if __name__ == "__main__":
    main()
