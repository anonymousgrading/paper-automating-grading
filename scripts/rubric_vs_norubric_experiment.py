"""
Rubric vs. No-Rubric Experiment (N=50, 13 questions).

Grades 50 random Exam 4 records with GPT-5.2 using a WITH_RUBRIC prompt,
then compares against the existing NO_RUBRIC results.

Usage:
    python scripts/rubric_vs_norubric_experiment.py              # run full experiment
    python scripts/rubric_vs_norubric_experiment.py --pilot       # 5 records only (test)
    python scripts/rubric_vs_norubric_experiment.py --analyze     # skip grading, analyze existing results
"""

import argparse
import json
import logging
import sys
import time
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from dotenv import load_dotenv
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

from grading_providers import call_grading_model, GradingAPIError


# ── Configuration ──────────────────────────────────────────────────────────

SEED = 42
N_SAMPLES = 50
MODEL_NAME = "gpt-5.2"
MODEL_PROVIDER = "openai"

# Output paths
OUT_DIR = ROOT_DIR / "Data" / "grading" / "rubric_experiment"
RESULTS_FILE = OUT_DIR / "with_rubric_grades.json"
ANALYSIS_FILE = OUT_DIR / "rubric_vs_norubric_analysis.json"
NORUBRIC_FILE = ROOT_DIR / "Data" / "grading" / "exam4" / "exam4_grades_gpt-5-2.json"


# ── WITH_RUBRIC Prompt Template ────────────────────────────────────────────

WITH_RUBRIC_TEMPLATE = """You are grading a student's Kotlin exam answer.

## Question
{question_text}

## Maximum Score
{max_score}

## Grading Criteria
{criteria}

## Student Answer
{student_answer}

## Instructions
Grade this answer on a scale from 0 to {max_score}.
Evaluate the student's answer against each grading criterion listed above.
Award points for each criterion that is satisfied.
Return ONLY a JSON object: {{"total_score": <number>}}
No explanation. No markdown. No extra text."""

NO_RUBRIC_TEMPLATE = """You are grading a student's Kotlin exam answer.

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


def load_config():
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_criteria_text(question_text, max_score):
    """
    Build rubric criteria from the question text itself.
    Since Exam 4 rubrics aren't in rubrics.json, we generate criteria 
    by decomposing the question requirements into scoring components.
    """
    # Try to load from rubrics.json first (Exams 1-3 have them)
    rubrics_path = ROOT_DIR / "rubrics" / "rubrics.json"
    with open(rubrics_path, "r", encoding="utf-8") as f:
        rubrics = json.load(f)
    
    # Build criteria from question structure for Exam 4
    # Each sub-requirement is worth proportional points
    parts = []
    # Split question into sub-parts (a), b), c), etc. or bullet points)
    import re
    sub_parts = re.split(r'\n[a-z]\)|●|\n\d+\.', question_text)
    sub_parts = [p.strip() for p in sub_parts if p.strip() and len(p.strip()) > 10]
    
    if len(sub_parts) <= 1:
        # Simple question, one criterion
        parts.append(f"- ({max_score} pts): Complete and correct implementation of the required functionality.")
    else:
        pts_each = round(max_score / len(sub_parts), 1)
        for i, part in enumerate(sub_parts[1:], 1):  # skip the intro part
            parts.append(f"- Criterion {i} ({pts_each} pts): {part[:200]}")
    
    return "\n".join(parts)


def parse_score(raw_text, max_score):
    """Parse total_score from model response."""
    import re
    text = raw_text.strip()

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


def select_samples(records, n=50, seed=42):
    """
    Select N samples stratified across all 13 questions.
    Ensures every question is represented (at least 3 per question).
    """
    random.seed(seed)
    
    # Group by question
    by_question = {}
    for r in records:
        qid = r["question_id"]
        if qid not in by_question:
            by_question[qid] = []
        by_question[qid].append(r)
    
    n_questions = len(by_question)
    per_question = max(3, n // n_questions)  # At least 3 per question
    
    selected = []
    for qid in sorted(by_question.keys()):
        pool = by_question[qid]
        k = min(per_question, len(pool))
        selected.extend(random.sample(pool, k))
    
    # If we have more than N, trim randomly
    if len(selected) > n:
        random.shuffle(selected)
        selected = selected[:n]
    
    # If we have fewer than N, add more randomly
    while len(selected) < n:
        all_remaining = [r for r in records if r not in selected]
        if not all_remaining:
            break
        selected.append(random.choice(all_remaining))
    
    return selected


def run_grading(samples, cfg, log):
    """Grade samples with WITH_RUBRIC prompt using GPT-5.2."""
    grading_cfg = cfg["grading"]
    results = []
    
    log.info(f"\n{'='*60}")
    log.info(f"Grading {len(samples)} samples with WITH_RUBRIC prompt")
    log.info(f"Model: {MODEL_PROVIDER}/{MODEL_NAME}")
    log.info(f"{'='*60}")
    
    success = 0
    fail = 0
    
    for i, record in enumerate(samples):
        criteria_text = build_criteria_text(
            record["question_text"], record["max_score"]
        )
        
        prompt = WITH_RUBRIC_TEMPLATE.format(
            question_text=record["question_text"],
            max_score=record["max_score"],
            criteria=criteria_text,
            student_answer=record["student_answer"],
        )
        
        try:
            raw = call_grading_model(
                provider=MODEL_PROVIDER,
                model=MODEL_NAME,
                prompt=prompt,
                temperature=grading_cfg["temperature"],
                max_tokens=grading_cfg["max_tokens"],
                retry_attempts=grading_cfg["retry_attempts"],
                retry_delay=grading_cfg["retry_delay"],
            )
        except GradingAPIError as e:
            log.error(f"  [{i+1}/{len(samples)}] API error: {e}")
            fail += 1
            results.append({
                "question_id": record["question_id"],
                "student_id": record["student_id"],
                "max_score": record["max_score"],
                "instructor_score": record["instructor_score"],
                "with_rubric_score": None,
                "raw_response": str(e),
                "parse_error": True,
            })
            continue
        
        score = parse_score(raw, record["max_score"])
        
        if score is None:
            fail += 1
            log.warning(f"  [{i+1}] parse fail: {raw[:80]}")
        else:
            success += 1
        
        results.append({
            "question_id": record["question_id"],
            "student_id": record["student_id"],
            "max_score": record["max_score"],
            "instructor_score": record["instructor_score"],
            "with_rubric_score": score,
            "raw_response": raw,
            "parse_error": score is None,
        })
        
        if (i + 1) % 10 == 0 or (i + 1) == len(samples):
            log.info(f"  [{i+1}/{len(samples)}] ok={success}, fail={fail}")
        
        time.sleep(grading_cfg.get("rate_limit_delay", 0.5))
    
    return results


def analyze_results(rubric_results, norubric_data, log):
    """Compare WITH_RUBRIC vs NO_RUBRIC results."""
    
    # Build lookup for NO_RUBRIC scores
    norubric_lookup = {}
    for r in norubric_data:
        key = (r["question_id"], r["student_id"])
        norubric_lookup[key] = r["model_score"]
    
    # Match pairs
    pairs = []
    for r in rubric_results:
        if r["with_rubric_score"] is None:
            continue
        key = (r["question_id"], r["student_id"])
        norubric_score = norubric_lookup.get(key)
        if norubric_score is None:
            continue
        pairs.append({
            "question_id": r["question_id"],
            "student_id": r["student_id"],
            "instructor_score": r["instructor_score"],
            "max_score": r["max_score"],
            "with_rubric_score": r["with_rubric_score"],
            "no_rubric_score": norubric_score,
            "rubric_error": abs(r["with_rubric_score"] - r["instructor_score"]),
            "norubric_error": abs(norubric_score - r["instructor_score"]),
        })
    
    if not pairs:
        log.error("No matched pairs found!")
        return None
    
    # Normalize errors by max_score for fair comparison
    rubric_errors_norm = np.array([p["rubric_error"] / p["max_score"] for p in pairs])
    norubric_errors_norm = np.array([p["norubric_error"] / p["max_score"] for p in pairs])
    
    rubric_errors_raw = np.array([p["rubric_error"] for p in pairs])
    norubric_errors_raw = np.array([p["norubric_error"] for p in pairs])
    
    instructor = np.array([p["instructor_score"] for p in pairs])
    rubric_scores = np.array([p["with_rubric_score"] for p in pairs])
    norubric_scores = np.array([p["no_rubric_score"] for p in pairs])
    
    # Metrics
    rubric_mae = float(np.mean(rubric_errors_raw))
    norubric_mae = float(np.mean(norubric_errors_raw))
    rubric_mae_norm = float(np.mean(rubric_errors_norm))
    norubric_mae_norm = float(np.mean(norubric_errors_norm))
    
    rubric_exact = float(np.mean(rubric_scores == instructor) * 100)
    norubric_exact = float(np.mean(norubric_scores == instructor) * 100)
    
    rubric_within05 = float(np.mean(rubric_errors_raw <= 0.5) * 100)
    norubric_within05 = float(np.mean(norubric_errors_raw <= 0.5) * 100)
    
    rubric_within10 = float(np.mean(rubric_errors_raw <= 1.0) * 100)
    norubric_within10 = float(np.mean(norubric_errors_raw <= 1.0) * 100)
    
    # Wilcoxon signed-rank test on raw errors
    try:
        w_stat, p_value = stats.wilcoxon(rubric_errors_raw, norubric_errors_raw)
        w_stat = float(w_stat)
        p_value = float(p_value)
    except Exception as e:
        log.warning(f"Wilcoxon test failed: {e}")
        w_stat = None
        p_value = None
    
    # Determine winner
    if norubric_mae < rubric_mae:
        winner = "NO_RUBRIC"
        improvement = ((rubric_mae - norubric_mae) / rubric_mae) * 100
    else:
        winner = "WITH_RUBRIC"
        improvement = ((norubric_mae - rubric_mae) / norubric_mae) * 100
    
    # Count per-question results
    question_results = {}
    for p in pairs:
        qid = p["question_id"]
        if qid not in question_results:
            question_results[qid] = {"rubric_errors": [], "norubric_errors": []}
        question_results[qid]["rubric_errors"].append(p["rubric_error"])
        question_results[qid]["norubric_errors"].append(p["norubric_error"])
    
    per_question = {}
    for qid, data in sorted(question_results.items()):
        r_mae = np.mean(data["rubric_errors"])
        n_mae = np.mean(data["norubric_errors"])
        per_question[qid] = {
            "rubric_MAE": round(float(r_mae), 4),
            "norubric_MAE": round(float(n_mae), 4),
            "winner": "NO_RUBRIC" if n_mae < r_mae else ("WITH_RUBRIC" if r_mae < n_mae else "TIE"),
            "n_samples": len(data["rubric_errors"]),
        }
    
    analysis = {
        "experiment": "Rubric vs No-Rubric Prompt Comparison",
        "model": f"{MODEL_PROVIDER}/{MODEL_NAME}",
        "n_samples": len(pairs),
        "n_questions": len(question_results),
        "seed": SEED,
        "timestamp": datetime.now().isoformat(),
        "overall": {
            "WITH_RUBRIC": {
                "MAE": round(rubric_mae, 4),
                "MAE_normalized": round(rubric_mae_norm, 4),
                "Exact_match_%": round(rubric_exact, 1),
                "Within_0.5_%": round(rubric_within05, 1),
                "Within_1.0_%": round(rubric_within10, 1),
            },
            "NO_RUBRIC": {
                "MAE": round(norubric_mae, 4),
                "MAE_normalized": round(norubric_mae_norm, 4),
                "Exact_match_%": round(norubric_exact, 1),
                "Within_0.5_%": round(norubric_within05, 1),
                "Within_1.0_%": round(norubric_within10, 1),
            },
            "winner": winner,
            "improvement_%": round(improvement, 1),
            "wilcoxon_W": w_stat,
            "wilcoxon_p": p_value,
            "significant_p005": p_value < 0.05 if p_value is not None else None,
        },
        "per_question": per_question,
    }
    
    # Print report
    log.info("\n" + "=" * 70)
    log.info("RUBRIC vs NO-RUBRIC EXPERIMENT RESULTS")
    log.info("=" * 70)
    log.info(f"  Samples: {len(pairs)} (across {len(question_results)} questions)")
    log.info(f"  Model:   {MODEL_PROVIDER}/{MODEL_NAME}")
    log.info("-" * 70)
    log.info(f"  {'Metric':<25} {'WITH_RUBRIC':>15} {'NO_RUBRIC':>15}")
    log.info(f"  {'-'*25} {'-'*15} {'-'*15}")
    log.info(f"  {'MAE':<25} {rubric_mae:>15.4f} {norubric_mae:>15.4f}")
    log.info(f"  {'MAE (normalized)':<25} {rubric_mae_norm:>15.4f} {norubric_mae_norm:>15.4f}")
    log.info(f"  {'Exact match %':<25} {rubric_exact:>14.1f}% {norubric_exact:>14.1f}%")
    log.info(f"  {'Within ±0.5 %':<25} {rubric_within05:>14.1f}% {norubric_within05:>14.1f}%")
    log.info(f"  {'Within ±1.0 %':<25} {rubric_within10:>14.1f}% {norubric_within10:>14.1f}%")
    log.info("-" * 70)
    log.info(f"  Winner: {winner} ({improvement:.1f}% lower MAE)")
    if p_value is not None:
        sig = "YES" if p_value < 0.05 else "NO"
        log.info(f"  Wilcoxon: W={w_stat:.0f}, p={p_value:.6f} (significant: {sig})")
    log.info("=" * 70)
    
    log.info("\nPer-question breakdown:")
    for qid, qr in sorted(per_question.items()):
        log.info(f"  {qid}: WITH_RUBRIC MAE={qr['rubric_MAE']:.3f}, "
                 f"NO_RUBRIC MAE={qr['norubric_MAE']:.3f} → {qr['winner']} (n={qr['n_samples']})")
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description="Rubric vs No-Rubric Experiment")
    parser.add_argument("--pilot", action="store_true", help="Only 5 records")
    parser.add_argument("--analyze", action="store_true", help="Analyze existing results only")
    args = parser.parse_args()
    
    # Setup logging
    log_dir = ROOT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_dir / f"rubric_experiment_{datetime.now():%Y%m%d_%H%M%S}.log",
                encoding="utf-8"
            ),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("rubric_exp")
    
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    cfg = load_config()
    
    # Load Exam 4 data
    exam4_path = ROOT_DIR / "Data" / "processed" / "test" / "processed_exam4.json"
    with open(exam4_path, "r", encoding="utf-8") as f:
        all_records = json.load(f)
    all_records = [r for r in all_records if r.get("instructor_score") is not None]
    
    # Load existing NO_RUBRIC results
    with open(NORUBRIC_FILE, "r", encoding="utf-8") as f:
        norubric_data = json.load(f)
    
    if args.analyze:
        # Skip grading, analyze existing
        if not RESULTS_FILE.exists():
            log.error(f"No results file found: {RESULTS_FILE}")
            sys.exit(1)
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            rubric_results = json.load(f)
        log.info(f"Loaded {len(rubric_results)} existing WITH_RUBRIC results")
    else:
        # Select samples
        n_samples = 5 if args.pilot else N_SAMPLES
        samples = select_samples(all_records, n=n_samples, seed=SEED)
        
        log.info(f"Selected {len(samples)} samples across "
                 f"{len(set(r['question_id'] for r in samples))} questions")
        
        # Grade with WITH_RUBRIC prompt
        rubric_results = run_grading(samples, cfg, log)
        
        # Save results
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(rubric_results, f, ensure_ascii=False, indent=2)
        log.info(f"\nSaved WITH_RUBRIC results: {RESULTS_FILE}")
    
    # Analyze
    analysis = analyze_results(rubric_results, norubric_data, log)
    
    if analysis:
        with open(ANALYSIS_FILE, "w", encoding="utf-8") as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)
        log.info(f"\nSaved analysis: {ANALYSIS_FILE}")


if __name__ == "__main__":
    main()
