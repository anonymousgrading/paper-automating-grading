"""
Phase 3 – Step 1: Synthetic Answer Generation
===============================================
Uses Claude Haiku to generate diverse Kotlin student answers
for training questions (Exam 1–3 only).

Methodological constraints:
  - Reference solution included for conceptual grounding only
  - Generalized mistake hints (no rubric-specific phrasing)
  - Minimum 1 answer per error_type category enforced
  - Temperature 0.75 for controlled diversity

Usage:
    python scripts/generate_synthetic.py --pilot   # 10 samples for exam1_q1
    python scripts/generate_synthetic.py           # full run (60 per question)
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

# ── setup ────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Valid error type categories
ERROR_TYPES = [
    "correct",
    "minor_mistake",
    "partial_implementation",
    "conceptual_misunderstanding",
    "compile_error",
    "alternative_valid",
]


def load_config() -> dict:
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(cfg: dict) -> logging.Logger:
    log_dir = ROOT_DIR / cfg["processing"]["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"generate_synthetic_{datetime.now():%Y%m%d_%H%M%S}.log"

    logger = logging.getLogger("gen_synthetic")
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

# Generalized mistake hints — deliberately non-rubric-specific
# to avoid synthetic data over-alignment to rubric phrasing.
GENERALIZED_MISTAKE_HINTS = [
    "Missing required keywords or modifiers",
    "Incorrect condition logic",
    "Misuse of constructors",
    "Incomplete implementation of requirements",
    "Logical errors in validation",
    "Wrong return types or missing return statements",
    "Confusion between similar language constructs",
]


def build_generation_prompt(rubric: dict, count: int) -> str:
    """
    Build the prompt for Claude Haiku to generate synthetic student answers.

    Design decisions:
      - Reference solution is for conceptual grounding ONLY (explicit anti-copy instruction)
      - Mistake hints are generalized (not rubric-specific)
      - At least 1 answer per error_type enforced in prompt
      - Question text stays in French (ecological validity)
      - System instructions in English
    """
    question_text = rubric["question_text"]
    max_score = rubric["max_score"]
    ref_solution = rubric["reference_solution"]

    mistake_hints = "\n".join(f"  - {h}" for h in GENERALIZED_MISTAKE_HINTS)
    error_type_list = ", ".join(f'"{t}"' for t in ERROR_TYPES)

    prompt = f"""You are simulating beginner-to-intermediate Kotlin students taking a programming exam.

## Task
Generate exactly {count} DIFFERENT student answers for the following exam question.
Each answer must be realistic Kotlin code that a real student might write.

## Exam Question (originally in French — preserve as-is)
{question_text}

Maximum score: {max_score} points

## Reference Solution (conceptual understanding only)
```kotlin
{ref_solution}
```

## STRICT CONSTRAINTS

1. **Property names must exactly match those defined in the exam question.**
   Do NOT translate or rename them. If the question specifies `nom`, `poste`, `salaire`,
   every student answer must use exactly `nom`, `poste`, `salaire` — never English equivalents
   like `name`, `position`, `salary`.

2. **The reference solution is provided for conceptual understanding only.**
   Do NOT copy its exact structure, formatting, or code organization.
   Generated answers must vary in style (indentation, comments, code organization,
   constructor patterns) while preserving the exact property names from the question.

3. **Strict definition of correctness:**
   A solution is "correct" ONLY if ALL functional requirements are implemented exactly
   as specified in the exam question — including init-block behavior, constructor
   delegation, default values, and validation logic. If any requirement is missing
   or implemented differently than specified, it is NOT correct.

## Error Type Categories (generation hints)
These labels guide diversity in generation. They are NOT authoritative correctness judgments —
final correctness will be determined by the grading pipeline.

You MUST generate at least one answer from EACH of the following categories:
- **correct**: Fully satisfies ALL requirements exactly as specified (different style, same property names)
- **minor_mistake**: Mostly correct but with 1-2 small errors (wrong operator, missing keyword, off-by-one)
- **partial_implementation**: Only implements some of the required functionality
- **conceptual_misunderstanding**: Shows fundamental confusion about the Kotlin concept being tested
- **compile_error**: Code that would fail to compile (missing brackets, wrong declarations, type mismatches)
- **alternative_valid**: A different but fully acceptable approach that satisfies ALL requirements

## Common Student Mistake Patterns (general guidance)
{mistake_hints}

## Output Format
Return a JSON array with exactly {count} objects. Each object must have:
- "synthetic_answer": the student's Kotlin code as a string (may contain newlines via \\n)
- "error_type": one of [{error_type_list}]

Rules:
1. Respond ONLY with the JSON array — no explanations, no markdown fences.
2. Ensure valid, parseable JSON.
3. Each answer must be a DIFFERENT implementation — no duplicates.
4. Include at least one answer from each error_type category.
5. ALL property/parameter names must match the exam question exactly — no renaming."""

    return prompt


# ── API interaction ──────────────────────────────────────────

def generate_batch(
    client: anthropic.Anthropic,
    model: str,
    rubric: dict,
    count: int,
    batch_index: int,
    logger: logging.Logger,
) -> list[dict]:
    """
    Call Claude to generate a batch of synthetic answers.
    Returns list of dicts with synthetic_answer and error_type.
    """
    prompt = build_generation_prompt(rubric, count)
    qid = rubric["question_id"]

    logger.info(f"  Requesting {count} answers for {qid} (batch {batch_index})...")

    try:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            temperature=0.75,  # Controlled diversity (per methodology)
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.content[0].text.strip()

        # Handle potential markdown fencing
        if raw_text.startswith("```"):
            lines = raw_text.split("\n")
            # Find the closing ``` and extract content between fences
            end_idx = len(lines) - 1
            while end_idx > 0 and not lines[end_idx].strip().startswith("```"):
                end_idx -= 1
            raw_text = "\n".join(lines[1:end_idx]).strip()

        answers = json.loads(raw_text)

        if not isinstance(answers, list):
            logger.error(f"  Expected list, got {type(answers)}")
            return []

        # Validate each answer
        valid = []
        for a in answers:
            if not isinstance(a, dict):
                logger.warning(f"  Skipping non-dict entry: {str(a)[:80]}")
                continue
            if "synthetic_answer" not in a or "error_type" not in a:
                logger.warning(f"  Skipping entry missing required fields: {str(a)[:80]}")
                continue
            # Normalize error_type
            etype = a["error_type"]
            if etype == "syntax_error":
                etype = "compile_error"  # backwards compat
            if etype not in ERROR_TYPES:
                logger.warning(f"  Unknown error_type '{etype}', keeping as-is")
            a["error_type"] = etype
            valid.append(a)

        logger.info(f"  Got {len(valid)}/{count} valid answers")

        # Log error_type distribution for this batch
        from collections import Counter
        dist = Counter(a["error_type"] for a in valid)
        logger.info(f"  Batch distribution: {dict(dist)}")

        return valid

    except json.JSONDecodeError as e:
        logger.error(f"  JSON parse error: {e}")
        logger.debug(f"  Raw response: {raw_text[:500]}")
        return []
    except anthropic.APIError as e:
        logger.error(f"  API error: {e}")
        return []


# ── main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic student answers")
    parser.add_argument("--pilot", action="store_true", help="Pilot mode: 10 samples for 1 question")
    parser.add_argument("--extended-pilot", action="store_true", help="Extended pilot: 10 samples for 3 diverse questions")
    args = parser.parse_args()

    cfg = load_config()
    logger = setup_logging(cfg)
    syn_cfg = cfg["synthetic"]

    # Determine mode
    if args.extended_pilot:
        mode_label = "EXTENDED PILOT"
    elif args.pilot:
        mode_label = "PILOT"
    else:
        mode_label = "FULL"

    logger.info("=" * 60)
    logger.info("Phase 3 – Step 1: Synthetic Answer Generation")
    logger.info(f"  Model: {syn_cfg['generation']['model']} ({syn_cfg['generation']['provider']})")
    logger.info(f"  Temperature: 0.75")
    logger.info(f"  Mode: {mode_label}")
    logger.info("=" * 60)

    # Load rubrics
    rubrics_path = ROOT_DIR / cfg["rubrics"]["output_file"]
    with open(rubrics_path, "r", encoding="utf-8") as f:
        rubrics = json.load(f)
    logger.info(f"  Loaded {len(rubrics)} rubrics")

    # Filter questions by mode
    if args.extended_pilot:
        # 3 diverse questions across exams & conceptual categories
        extended_qids = ["exam1_q6", "exam2_q1", "exam3_q6"]
        count = syn_cfg["pilot_count"]
        rubrics = [r for r in rubrics if r["question_id"] in extended_qids]
        logger.info(f"  Extended pilot: {count} samples × {len(rubrics)} questions")
        logger.info(f"  Questions: {[r['question_id'] + ' (' + r['topic'] + ')' for r in rubrics]}")
    elif args.pilot:
        pilot_qid = syn_cfg["pilot_question"]
        count = syn_cfg["pilot_count"]
        rubrics = [r for r in rubrics if r["question_id"] == pilot_qid]
        logger.info(f"  Pilot: {count} samples for {pilot_qid}")
    else:
        count = syn_cfg["samples_per_question"]
        logger.info(f"  Full: {count} samples × {len(rubrics)} questions")

    # Verify no Exam 4
    exam4 = [r for r in rubrics if r["exam"] == 4]
    assert len(exam4) == 0, "ABORT: Exam 4 detected in rubrics — data leakage!"

    # Initialize client
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    model = syn_cfg["generation"]["model"]

    # Generate
    all_records = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for rubric in rubrics:
        qid = rubric["question_id"]
        logger.info(f"Processing {qid}...")

        # Split into batches of 10 to avoid token limits and improve diversity
        batch_size = 10
        remaining = count
        batch_idx = 0

        while remaining > 0:
            batch_count = min(batch_size, remaining)
            answers = generate_batch(client, model, rubric, batch_count, batch_idx, logger)

            for a in answers:
                record = {
                    "question_id": qid,
                    "exam": rubric["exam"],
                    "max_score": rubric["max_score"],
                    "question_text": rubric["question_text"],
                    "synthetic_answer": a["synthetic_answer"],
                    "error_type": a["error_type"],
                    "generation_model": model,
                    "generated_at": timestamp,
                }
                all_records.append(record)

            remaining -= batch_count
            batch_idx += 1

            # Rate limiting: small delay between batches
            if remaining > 0:
                time.sleep(1)

    # Save output
    out_dir = ROOT_DIR / syn_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.extended_pilot:
        out_file = out_dir / "extended_pilot_synthetic.json"
    elif args.pilot:
        out_file = out_dir / "pilot_synthetic.json"
    else:
        out_file = out_dir / "raw_synthetic.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    logger.info("-" * 60)
    logger.info(f"Generated {len(all_records)} synthetic answers")
    logger.info(f"Saved → {out_file}")

    # Final stats
    from collections import Counter
    type_dist = Counter(r["error_type"] for r in all_records)
    logger.info(f"Error type distribution: {dict(type_dist)}")

    # Check coverage
    missing_types = set(ERROR_TYPES) - set(type_dist.keys())
    if missing_types:
        logger.warning(f"  ⚠ Missing error types: {missing_types}")
    else:
        logger.info("  ✓ All 6 error types represented")

    logger.info("Step 1 complete.")


if __name__ == "__main__":
    main()
