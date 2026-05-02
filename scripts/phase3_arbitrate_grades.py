"""
Phase 4 – Arbitration
======================
Reads per-model raw grades and produces final scores using median arbitration.

Algorithm:
  - For each record, collect all model scores
  - D = (max(scores) - min(scores)) / max_score
  - If D < 0.20  → final_score = median (sorted[1] for 3 models)
  - If D >= 0.20 → flagged for human review

Outputs:
  - grades_{dataset}_final.json   — all records with final_score + agreement_status
  - grades_{dataset}_disagreements.json — flagged records only

Usage:
    python scripts/arbitrate_grades.py --dataset B
    python scripts/arbitrate_grades.py --dataset C
"""

import argparse
import json
import logging
import sys
from collections import Counter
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
    log_file = log_dir / f"arbitrate_{dataset_label}_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger("arbitration")
    logger.setLevel(cfg["processing"]["logging_level"])
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ── arbitration ──────────────────────────────────────────────

def arbitrate_record(record: dict, threshold: float, model_names: list[str]) -> dict:
    """
    Arbitrate a single record's grades from multiple models.

    Returns the record augmented with:
      - final_score: float or None
      - agreement_status: "agreed" | "disagreement" | "incomplete"
      - disagreement_D: float
      - model_scores: dict of model → score
    """
    grades = record.get("grades", {})
    max_score = record["max_score"]

    # Collect valid scores
    model_scores = {}
    for model in model_names:
        if model in grades and grades[model].get("total_score") is not None:
            model_scores[model] = grades[model]["total_score"]

    result = {
        **record,
        "model_scores": model_scores,
    }

    # Need at least 2 scores to arbitrate (ideally 3)
    if len(model_scores) < 2:
        result["final_score"] = None
        result["agreement_status"] = "incomplete"
        result["disagreement_D"] = None
        return result

    scores = list(model_scores.values())

    # Disagreement metric: D = (max - min) / max_score
    spread = max(scores) - min(scores)
    D = spread / max_score if max_score > 0 else 0.0

    result["disagreement_D"] = round(D, 4)

    if D >= threshold:
        # Disagreement — flag for human review
        result["final_score"] = None
        result["agreement_status"] = "disagreement"
    else:
        # Agreed — use median
        scores_sorted = sorted(scores)
        if len(scores_sorted) == 3:
            result["final_score"] = scores_sorted[1]  # median of 3
        elif len(scores_sorted) == 2:
            result["final_score"] = (scores_sorted[0] + scores_sorted[1]) / 2
        else:
            result["final_score"] = scores_sorted[0]
        result["agreement_status"] = "agreed"

    return result


# ── main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 4 — Arbitrate multi-model grades")
    parser.add_argument("--dataset", required=True, choices=["B", "C"],
                        help="Dataset to arbitrate (B or C)")
    args = parser.parse_args()

    cfg = load_config()
    grading_cfg = cfg["grading"]
    logger = setup_logging(cfg, args.dataset)
    threshold = grading_cfg["disagreement_threshold"]
    model_names = [m["name"] for m in grading_cfg["models"]]

    logger.info("=" * 60)
    logger.info("Phase 4 – Arbitration")
    logger.info(f"  Dataset: {args.dataset}")
    logger.info(f"  Threshold: {threshold}")
    logger.info(f"  Models: {model_names}")
    logger.info("=" * 60)

    # Load raw grades
    out_dir = ROOT_DIR / grading_cfg["output_dir"]
    raw_file = out_dir / f"grades_{args.dataset}_raw.json"

    if not raw_file.exists():
        logger.error(f"Raw grades file not found: {raw_file}")
        logger.error("Run grade_synthetic.py first.")
        sys.exit(1)

    with open(raw_file, "r", encoding="utf-8") as f:
        raw_records = json.load(f)
    logger.info(f"  Loaded {len(raw_records)} records from {raw_file.name}")

    # Arbitrate each record
    final_records = []
    disagreements = []

    for record in raw_records:
        result = arbitrate_record(record, threshold, model_names)
        final_records.append(result)

        if result["agreement_status"] == "disagreement":
            disagreements.append(result)

    # Save final grades
    final_file = out_dir / f"grades_{args.dataset}_final.json"
    with open(final_file, "w", encoding="utf-8") as f:
        json.dump(final_records, f, ensure_ascii=False, indent=2)
    logger.info(f"  Saved final grades → {final_file}")

    # Save disagreements
    disagree_file = out_dir / f"grades_{args.dataset}_disagreements.json"
    with open(disagree_file, "w", encoding="utf-8") as f:
        json.dump(disagreements, f, ensure_ascii=False, indent=2)
    logger.info(f"  Saved disagreements → {disagree_file}")

    # ── Summary stats ────────────────────────────────────────
    logger.info("-" * 60)
    logger.info("SUMMARY")
    logger.info("-" * 60)

    status_counts = Counter(r["agreement_status"] for r in final_records)
    total = len(final_records)
    agreed = status_counts.get("agreed", 0)
    disagreed = status_counts.get("disagreement", 0)
    incomplete = status_counts.get("incomplete", 0)

    logger.info(f"  Total records:   {total}")
    logger.info(f"  Agreed:          {agreed} ({agreed/total*100:.1f}%)")
    logger.info(f"  Disagreement:    {disagreed} ({disagreed/total*100:.1f}%)")
    logger.info(f"  Incomplete:      {incomplete} ({incomplete/total*100:.1f}%)")

    # Per-question breakdown
    logger.info("")
    logger.info("Per-question breakdown:")
    per_q = {}
    for r in final_records:
        qid = r["question_id"]
        if qid not in per_q:
            per_q[qid] = {"agreed": 0, "disagreement": 0, "incomplete": 0, "total": 0}
        per_q[qid][r["agreement_status"]] += 1
        per_q[qid]["total"] += 1

    for qid in sorted(per_q.keys()):
        q = per_q[qid]
        d_pct = q["disagreement"] / q["total"] * 100 if q["total"] > 0 else 0
        logger.info(
            f"  {qid}: {q['total']} total, "
            f"{q['agreed']} agreed, {q['disagreement']} disagreed ({d_pct:.0f}%)"
        )

    # Mean disagreement D for agreed records
    d_values = [r["disagreement_D"] for r in final_records if r["disagreement_D"] is not None]
    if d_values:
        mean_d = sum(d_values) / len(d_values)
        logger.info(f"\n  Mean D across all records: {mean_d:.4f}")

    # Score distribution for agreed records
    agreed_scores = [r["final_score"] for r in final_records if r["agreement_status"] == "agreed"]
    if agreed_scores:
        avg_score = sum(agreed_scores) / len(agreed_scores)
        logger.info(f"  Mean final score (agreed): {avg_score:.2f}")

    logger.info("Arbitration complete.")


if __name__ == "__main__":
    main()
