"""
Phase 1 – Data Restructuring & Sanitization
=============================================
Converts wide-format exam CSVs into long-format JSON suitable for
LLM fine-tuning.  All paths are read from config.yaml.

Usage:
    python scripts/preprocess.py
"""

import csv
import json
import logging
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from datetime import datetime

import yaml

# ── helpers ──────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT_DIR / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict) -> logging.Logger:
    log_dir = ROOT_DIR / cfg["processing"]["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"preprocess_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger("preprocess")
    logger.setLevel(cfg["processing"]["logging_level"])

    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# ── column detection ─────────────────────────────────────────

# Suffix variants across the three exams
SUFFIX_RESPONSE = re.compile(
    r"^(.+?)\s*-\s*(?:Reponse|Réponse)", re.IGNORECASE
)
SUFFIX_MAX = re.compile(
    r"^(.+?)\s*-\s*(?:Bareme Max|Barème Max)", re.IGNORECASE
)
SUFFIX_SCORE = re.compile(
    r"^(.+?)\s*-\s*(?:Note Donnee|Note Donnée|Note Attribuée|Note Attribuee)",
    re.IGNORECASE,
)
SUFFIX_FEEDBACK = re.compile(
    r"^(.+?)\s*-\s*Feedback", re.IGNORECASE
)

# Known errors in CSV headers (Google Forms mistakes).
# Map: (exam_id, question_order) → corrected question text.
QUESTION_TEXT_CORRECTIONS: dict[tuple[int, int], str] = {
    (1, 3): (
        "7. Classe Manager (1 pts)\n"
        "Créez une classe Manager qui hérite de Employe.\n"
        "Implémentez l'interface Prime.\n"
        "La prime d'un manager correspond à 20% de son salaire."
    ),
}


def detect_question_groups(header_row: list[str]) -> OrderedDict:
    """
    Return an OrderedDict mapping question_prefix → {
        'response_idx', 'max_idx', 'score_idx', 'feedback_idx'
    }.

    Handles two CSV conventions:
      - CC1/CC2: response column has " - Reponse" suffix
      - CC3: response column is the bare prefix (no suffix)
    """
    groups: OrderedDict = OrderedDict()
    matched_indices: set[int] = set()

    # ── Pass 1: match columns with known suffixes ──
    for idx, col in enumerate(header_row):
        col_clean = col.split("\n")[0].strip()

        for pattern, key in [
            (SUFFIX_RESPONSE, "response_idx"),
            (SUFFIX_MAX, "max_idx"),
            (SUFFIX_SCORE, "score_idx"),
            (SUFFIX_FEEDBACK, "feedback_idx"),
        ]:
            m = pattern.match(col_clean)
            if m:
                prefix = m.group(1).strip()
                if prefix not in groups:
                    groups[prefix] = {}
                groups[prefix][key] = idx
                matched_indices.add(idx)
                break

    # ── Pass 2: for groups missing a response column, find the bare-prefix column ──
    # Build a lookup of first-line text → column index for unmatched columns
    bare_cols: list[tuple[str, int]] = []
    for idx, col in enumerate(header_row):
        if idx in matched_indices:
            continue
        col_clean = col.split("\n")[0].strip()
        if col_clean:
            bare_cols.append((col_clean, idx))

    for prefix, indices in groups.items():
        if "response_idx" not in indices:
            for col_text, col_idx in bare_cols:
                if col_text == prefix or col_text.startswith(prefix):
                    indices["response_idx"] = col_idx
                    break

    return groups


def extract_question_text(header_cell: str) -> str:
    """
    The question text is embedded in the header cell of the 'Reponse'
    column, typically after the first line (which is the column name).
    Extract everything after the first newline.
    """
    parts = header_cell.split("\n", 1)
    if len(parts) > 1:
        return parts[1].strip()
    return parts[0].strip()


# ── CSV reading ──────────────────────────────────────────────

def read_csv_raw(filepath: Path) -> tuple[list[str], list[list[str]]]:
    """
    Read CSV handling multiline cells and double-double-quote escaping.
    Returns (header_row, data_rows).
    Uses io.StringIO so csv.reader correctly handles newlines inside quoted fields.
    """
    import io

    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()

    reader = csv.reader(io.StringIO(raw), delimiter=",", quotechar='"')
    rows = list(reader)

    if not rows:
        return [], []

    return rows[0], rows[1:]


# ── main processing ──────────────────────────────────────────

def process_exam(
    csv_path: Path,
    exam_id: int,
    logger: logging.Logger,
) -> tuple[list[dict], dict]:
    """
    Process one exam CSV → list of records + stats dict.
    """
    logger.info(f"Processing exam {exam_id}: {csv_path.name}")

    header, data_rows = read_csv_raw(csv_path)
    logger.info(f"  Columns: {len(header)}, Student rows: {len(data_rows)}")

    groups = detect_question_groups(header)
    logger.info(f"  Detected {len(groups)} question groups: {list(groups.keys())}")

    records = []
    removed_empty = 0
    removed_null = 0
    question_stats = {}

    for q_order, (prefix, indices) in enumerate(groups.items(), start=1):
        resp_idx = indices.get("response_idx")
        max_idx = indices.get("max_idx")
        score_idx = indices.get("score_idx")

        if resp_idx is None:
            logger.warning(f"  Skipping group '{prefix}' – no response column found")
            continue

        # Extract question text from header cell
        question_text = extract_question_text(header[resp_idx])
        question_id = f"exam{exam_id}_q{q_order}"

        # Apply manual corrections for known CSV header errors
        correction_key = (exam_id, q_order)
        if correction_key in QUESTION_TEXT_CORRECTIONS:
            question_text = QUESTION_TEXT_CORRECTIONS[correction_key]
            logger.info(f"  Applied text correction for {question_id}")

        q_scores = []

        for row in data_rows:
            # Guard against short rows
            if resp_idx >= len(row):
                removed_null += 1
                continue

            student_answer = row[resp_idx].strip() if row[resp_idx] else ""

            # Skip empty / null answers
            if not student_answer:
                removed_empty += 1
                continue

            # Parse student_id from first column
            try:
                student_id = int(row[0].strip())
            except (ValueError, IndexError):
                removed_null += 1
                continue

            # Parse max_score
            max_score = None
            if max_idx is not None and max_idx < len(row):
                try:
                    max_score = float(row[max_idx].strip().replace(",", "."))
                except (ValueError, IndexError):
                    pass

            # Parse instructor_score
            instructor_score = None
            if score_idx is not None and score_idx < len(row):
                try:
                    instructor_score = float(
                        row[score_idx].strip().replace(",", ".")
                    )
                except (ValueError, IndexError):
                    pass

            # Skip if no score at all (likely truly empty submission)
            if max_score is None and instructor_score is None:
                removed_null += 1
                continue

            record = {
                "exam": exam_id,
                "student_id": student_id,
                "question_id": question_id,
                "question_text": question_text,
                "student_answer": student_answer,
                "max_score": max_score,
                "instructor_score": instructor_score,
            }
            records.append(record)
            if instructor_score is not None:
                q_scores.append(instructor_score)

        # Per-question stats
        if q_scores:
            question_stats[question_id] = {
                "prefix": prefix,
                "count": len(q_scores),
                "max_possible": max_score,
                "mean": round(sum(q_scores) / len(q_scores), 3),
                "min": min(q_scores),
                "max": max(q_scores),
                "std": round(
                    (
                        sum((s - sum(q_scores) / len(q_scores)) ** 2 for s in q_scores)
                        / len(q_scores)
                    )
                    ** 0.5,
                    3,
                ),
            }

    stats = {
        "exam_id": exam_id,
        "filename": csv_path.name,
        "num_students": len(data_rows),
        "num_questions": len(groups),
        "total_records": len(records),
        "removed_empty": removed_empty,
        "removed_null": removed_null,
        "question_stats": question_stats,
    }

    logger.info(
        f"  Results: {stats['total_records']} records, "
        f"{removed_empty} empty + {removed_null} null removed"
    )

    return records, stats


# ── report generation ────────────────────────────────────────

def generate_report(all_stats: list[dict], report_path: Path):
    lines = [
        "# Phase 1 – Summary Report",
        f"\n_Generated: {datetime.now():%Y-%m-%d %H:%M:%S}_\n",
    ]

    for s in all_stats:
        lines.append(f"## Exam {s['exam_id']} — `{s['filename']}`\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Students | {s['num_students']} |")
        lines.append(f"| Questions | {s['num_questions']} |")
        lines.append(f"| Total records | {s['total_records']} |")
        lines.append(f"| Removed (empty) | {s['removed_empty']} |")
        lines.append(f"| Removed (null) | {s['removed_null']} |")
        lines.append("")

        lines.append("### Score Distribution\n")
        lines.append(
            "| Question ID | Prefix | Count | Max Possible | Mean | Min | Max | Std |"
        )
        lines.append(
            "|-------------|--------|-------|-------------|------|-----|-----|-----|"
        )
        for qid, qs in s["question_stats"].items():
            lines.append(
                f"| {qid} | {qs['prefix']} | {qs['count']} | "
                f"{qs['max_possible']} | {qs['mean']} | {qs['min']} | "
                f"{qs['max']} | {qs['std']} |"
            )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ── entry point ──────────────────────────────────────────────

def main():
    cfg = load_config()
    logger = setup_logging(cfg)
    logger.info("=" * 60)
    logger.info("Phase 1 – Data Restructuring & Sanitization")
    logger.info("=" * 60)

    raw_dir = ROOT_DIR / cfg["data"]["raw_dir"]
    out_dir = ROOT_DIR / cfg["data"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_stats = []

    for exam_entry in cfg["data"]["exams"]:
        csv_path = raw_dir / exam_entry["filename"]
        exam_id = exam_entry["exam_id"]

        if not csv_path.exists():
            logger.error(f"File not found: {csv_path}")
            continue

        records, stats = process_exam(csv_path, exam_id, logger)

        # Save JSON
        out_file = out_dir / f"processed_exam{exam_id}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        logger.info(f"  Saved → {out_file}")

        all_stats.append(stats)
    # ── Process held-out test data (if configured) ──
    test_cfg = cfg["data"].get("test_data")
    if test_cfg:
        test_csv = raw_dir / test_cfg["filename"]
        test_id = test_cfg["exam_id"]
        test_out = ROOT_DIR / test_cfg["output_dir"]
        test_out.mkdir(parents=True, exist_ok=True)

        if test_csv.exists():
            logger.info("-" * 60)
            logger.info("Processing HELD-OUT test set (not for training)")
            records, stats = process_exam(test_csv, test_id, logger)

            out_file = test_out / f"processed_exam{test_id}.json"
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False, indent=2)
            logger.info(f"  Saved → {out_file}")

            all_stats.append(stats)
        else:
            logger.warning(f"Test file not found: {test_csv}")

    # Generate summary report
    report_path = ROOT_DIR / cfg["reports"]["output_dir"] / "phase1_summary.md"
    generate_report(all_stats, report_path)
    logger.info(f"Summary report → {report_path}")
    logger.info("Phase 1 complete.")


if __name__ == "__main__":
    main()
