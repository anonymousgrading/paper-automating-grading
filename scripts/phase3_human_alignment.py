"""
Phase 4 – Human Alignment Analysis
====================================
Post-hoc analysis tool for disagreement cases after instructor review.

Workflow:
  1. Arbitration flags disagreement records → grades_{dataset}_disagreements.json
  2. Instructor reviews disagreements and assigns human scores
     (manually or via provided template)
  3. This script enriches each record with alignment metadata and
     computes aggregate model-vs-instructor statistics

This is OBSERVATIONAL ONLY:
  - Does NOT modify arbitration logic
  - Does NOT alter final scores retroactively
  - Does NOT feed back into the grading pipeline

Outputs:
  - data/grading/grades_{dataset}_disagreements_with_human.json
  - data/grading/human_alignment_summary_{dataset}.json

Usage:
    # Step 1: Generate template for instructor to fill in human scores
    python scripts/human_alignment.py --dataset B --generate-template

    # Step 2: Instructor fills in human_scores in the generated template:
    #   data/grading/human_review_template_B.json
    #   (set "human_score" for each record)

    # Step 3: Run alignment analysis using the filled template
    python scripts/human_alignment.py --dataset B --human-scores data/grading/human_review_template_B.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

# ── setup ────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict, dataset_label: str) -> logging.Logger:
    log_dir = ROOT_DIR / cfg["processing"]["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"human_alignment_{dataset_label}_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger("human_alignment")
    logger.setLevel(cfg["processing"]["logging_level"])
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ── template generation ──────────────────────────────────────

def generate_review_template(disagreements: list[dict], out_path: Path, logger: logging.Logger):
    """
    Generate a JSON template for the instructor to fill in human scores.
    Each record gets a "human_score" field set to null — instructor fills it.
    """
    template = []
    for record in disagreements:
        template.append({
            "answer_hash": record["answer_hash"],
            "question_id": record["question_id"],
            "max_score": record["max_score"],
            "synthetic_answer": record["synthetic_answer"],
            "model_scores": record["model_scores"],
            "disagreement_D": record["disagreement_D"],
            "human_score": None,  # ← instructor fills this
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    logger.info(f"  Generated review template with {len(template)} records → {out_path}")
    logger.info(f"  Instructor: set 'human_score' for each record, then run --human-scores")


# ── alignment enrichment ─────────────────────────────────────

def enrich_record(record: dict, human_score: float, model_names: list[str]) -> dict:
    """
    Enrich a single disagreement record with human alignment metadata.

    Adds:
      - human_score
      - absolute_error_per_model: {model: |model_score - human_score|}
      - closest_model: model with minimum absolute error
      - over_penalization: {model: True/False} (model_score < human_score)
      - under_penalization: {model: True/False} (model_score > human_score)
    """
    model_scores = record.get("model_scores", {})

    # Compute per-model absolute error
    absolute_error = {}
    over_penalization = {}
    under_penalization = {}

    for model in model_names:
        if model in model_scores and model_scores[model] is not None:
            ms = model_scores[model]
            absolute_error[model] = round(abs(ms - human_score), 4)
            over_penalization[model] = ms < human_score
            under_penalization[model] = ms > human_score

    # Find closest model (minimum absolute error)
    closest_model = None
    if absolute_error:
        closest_model = min(absolute_error, key=absolute_error.get)

    enriched = {
        **record,
        "human_score": human_score,
        "absolute_error_per_model": absolute_error,
        "closest_model": closest_model,
        "over_penalization": over_penalization,
        "under_penalization": under_penalization,
    }

    return enriched


# ── aggregate statistics ─────────────────────────────────────

def compute_alignment_summary(
    enriched_records: list[dict],
    model_names: list[str],
    dataset_label: str,
) -> dict:
    """
    Compute aggregate alignment statistics across all enriched disagreement records.

    Returns dict with:
      - per_model: MAE, closest_pct, over_penalization_rate, under_penalization_rate
      - overall: total_disagreements, dataset
    """
    total = len(enriched_records)
    if total == 0:
        return {"dataset": dataset_label, "total_disagreements": 0, "per_model": {}}

    per_model = {}

    for model in model_names:
        errors = []
        closest_count = 0
        over_count = 0
        under_count = 0
        valid_count = 0

        for record in enriched_records:
            ae = record.get("absolute_error_per_model", {})
            op = record.get("over_penalization", {})
            up = record.get("under_penalization", {})

            if model in ae:
                errors.append(ae[model])
                valid_count += 1

                if record.get("closest_model") == model:
                    closest_count += 1
                if op.get(model, False):
                    over_count += 1
                if up.get(model, False):
                    under_count += 1

        if valid_count > 0:
            mae = round(sum(errors) / valid_count, 4)
            closest_pct = round(closest_count / valid_count * 100, 2)
            over_rate = round(over_count / valid_count * 100, 2)
            under_rate = round(under_count / valid_count * 100, 2)
        else:
            mae = None
            closest_pct = None
            over_rate = None
            under_rate = None

        per_model[model] = {
            "mae_vs_instructor": mae,
            "closest_to_instructor_pct": closest_pct,
            "over_penalization_rate_pct": over_rate,
            "under_penalization_rate_pct": under_rate,
            "valid_comparisons": valid_count,
        }

    return {
        "dataset": dataset_label,
        "total_disagreements": total,
        "per_model": per_model,
    }


# ── main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Phase 4 — Human Alignment Analysis (observational only)"
    )
    parser.add_argument("--dataset", required=True, choices=["B", "C"],
                        help="Dataset to analyze (B or C)")
    parser.add_argument("--generate-template", action="store_true",
                        help="Generate a review template for instructor to fill in human scores")
    parser.add_argument("--human-scores", default=None,
                        help="Path to filled-in human scores JSON file")
    args = parser.parse_args()

    cfg = load_config()
    grading_cfg = cfg["grading"]
    logger = setup_logging(cfg, args.dataset)
    model_names = [m["name"] for m in grading_cfg["models"]]
    out_dir = ROOT_DIR / grading_cfg["output_dir"]

    logger.info("=" * 60)
    logger.info("Phase 4 – Human Alignment Analysis")
    logger.info("  ⚠ OBSERVATIONAL ONLY — does not modify scores or arbitration")
    logger.info(f"  Dataset: {args.dataset}")
    logger.info(f"  Models: {model_names}")
    logger.info("=" * 60)

    # Load disagreements
    disagree_file = out_dir / f"grades_{args.dataset}_disagreements.json"
    if not disagree_file.exists():
        logger.error(f"Disagreements file not found: {disagree_file}")
        logger.error("Run arbitrate_grades.py first.")
        sys.exit(1)

    with open(disagree_file, "r", encoding="utf-8") as f:
        disagreements = json.load(f)
    logger.info(f"  Loaded {len(disagreements)} disagreement records")

    # ── Mode: Generate template ──────────────────────────────
    if args.generate_template:
        template_path = out_dir / f"human_review_template_{args.dataset}.json"
        generate_review_template(disagreements, template_path, logger)
        logger.info("Template generation complete.")
        return

    # ── Mode: Alignment analysis ─────────────────────────────
    if args.human_scores is None:
        logger.error("Either --generate-template or --human-scores is required.")
        sys.exit(1)

    # Load human scores
    human_path = Path(args.human_scores)
    if not human_path.is_absolute():
        human_path = ROOT_DIR / human_path
    if not human_path.exists():
        logger.error(f"Human scores file not found: {human_path}")
        sys.exit(1)

    with open(human_path, "r", encoding="utf-8") as f:
        human_records = json.load(f)
    logger.info(f"  Loaded {len(human_records)} human-scored records")

    # Build lookup: answer_hash → human_score
    human_map = {}
    missing_scores = 0
    for hr in human_records:
        h = hr.get("answer_hash")
        hs = hr.get("human_score")
        if h and hs is not None:
            human_map[h] = float(hs)
        else:
            missing_scores += 1

    if missing_scores > 0:
        logger.warning(f"  {missing_scores} records have no human_score — skipping them")

    logger.info(f"  Valid human scores: {len(human_map)}")

    # Enrich each disagreement record
    enriched = []
    for record in disagreements:
        ans_h = record.get("answer_hash")
        if ans_h in human_map:
            hs = human_map[ans_h]
            enriched_record = enrich_record(record, hs, model_names)
            enriched.append(enriched_record)
        else:
            logger.debug(f"  Skipping {record['question_id']} ({ans_h[:8]}...) — no human score")

    logger.info(f"  Enriched {len(enriched)} records with human alignment metadata")

    # Save enriched disagreements
    enriched_file = out_dir / f"grades_{args.dataset}_disagreements_with_human.json"
    with open(enriched_file, "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)
    logger.info(f"  Saved → {enriched_file}")

    # Compute and save summary statistics
    summary = compute_alignment_summary(enriched, model_names, args.dataset)
    summary_file = out_dir / f"human_alignment_summary_{args.dataset}.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"  Saved → {summary_file}")

    # ── Print summary ────────────────────────────────────────
    logger.info("-" * 60)
    logger.info("HUMAN ALIGNMENT SUMMARY")
    logger.info("-" * 60)
    logger.info(f"  Total disagreements analyzed: {summary['total_disagreements']}")
    logger.info("")

    for model, stats in summary["per_model"].items():
        logger.info(f"  {model}:")
        logger.info(f"    MAE vs instructor:       {stats['mae_vs_instructor']}")
        logger.info(f"    Closest to instructor:   {stats['closest_to_instructor_pct']}%")
        logger.info(f"    Over-penalization rate:   {stats['over_penalization_rate_pct']}%")
        logger.info(f"    Under-penalization rate:  {stats['under_penalization_rate_pct']}%")
        logger.info("")

    logger.info("Human alignment analysis complete.")
    logger.info("⚠ This analysis is observational — no scores were modified.")


if __name__ == "__main__":
    main()
