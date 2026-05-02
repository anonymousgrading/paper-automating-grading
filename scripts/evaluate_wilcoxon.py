"""
Wilcoxon Signed-Rank Test — Statistical Significance of Grading Performance
============================================================================
Compares the fine-tuned Qwen3.5-0.8B model against the three commercial APIs
(GPT-5.2, Gemini-3.1-Pro, DeepSeek-V3.2) on the held-out Exam 4 test set.

DATA SOURCES:
  - Fine-tuned model predictions : Data/results/qwen35_08b_finetuned_predictions.json
      Fields: index, expected_score, predicted_score, max_score
  - Commercial API grades        : Data/grading/exam4/exam4_grades_{model}.json
      Fields: question_id, student_id, max_score, instructor_score, model_score

The test uses paired absolute errors |predicted - instructor| per record.
Null hypothesis H0: the two error distributions are identical.

OUTPUT:
  - Per-comparison: W statistic, p-value, significance flag, effect size (r)
  - Score granularity analysis: how many instructor scores are non-0.5-step values
  - Summary table ready to paste into the paper
"""

import json
import numpy as np
from scipy.stats import wilcoxon
from pathlib import Path

# ─────────────────────────────────────────────
# PATHS  (relative to project root)
# ─────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent  # project root

FT_PATH    = BASE / "Data/results/qwen35_08b_finetuned_predictions.json"
GPT_PATH   = BASE / "Data/grading/exam4/exam4_grades_gpt-5-2.json"
GEMINI_PATH= BASE / "Data/grading/exam4/exam4_grades_gemini-3-1-pro-preview.json"
DS_PATH    = BASE / "Data/grading/exam4/exam4_grades_deepseek-chat.json"


# ─────────────────────────────────────────────
# LOAD FINE-TUNED MODEL PREDICTIONS
# ─────────────────────────────────────────────
def load_finetuned(path: Path):
    """
    Returns parallel lists: instructor_scores, predicted_scores
    sorted by index so they align with API data loaded by student order.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Sort by index to guarantee order
    data.sort(key=lambda x: x["index"])

    instructor = [r["expected_score"] for r in data]
    predicted  = [r["predicted_score"] for r in data]
    return np.array(instructor), np.array(predicted)


# ─────────────────────────────────────────────
# LOAD COMMERCIAL API GRADES
# ─────────────────────────────────────────────
def load_api_grades(path: Path):
    """
    Returns parallel lists: instructor_scores, model_scores
    Records are already ordered by (question_id, student_id) in the file.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    instructor = [r["instructor_score"] for r in data]
    model      = [r["model_score"]      for r in data]
    return np.array(instructor), np.array(model)


# ─────────────────────────────────────────────
# WILCOXON TEST HELPER
# ─────────────────────────────────────────────
def run_wilcoxon(errors_a: np.ndarray, errors_b: np.ndarray,
                 name_a: str, name_b: str):
    """
    Paired Wilcoxon signed-rank test on absolute errors.
    H0: errors_a and errors_b come from the same distribution.
    Positive difference = Model B (baseline) has larger errors → Model A is better.
    """
    assert len(errors_a) == len(errors_b), \
        f"Length mismatch: {name_a}={len(errors_a)}, {name_b}={len(errors_b)}"

    n = len(errors_a)
    diff = errors_b - errors_a   # positive → B is worse than A

    # Wilcoxon requires at least some non-zero differences
    non_zero = np.sum(diff != 0)

    stat, p_value = wilcoxon(errors_b, errors_a, alternative="greater")
    # alternative="greater": H1 = errors_b > errors_a, i.e., B is worse

    # Effect size r = Z / sqrt(N)  (rank-biserial approximation for Wilcoxon)
    from scipy.stats import norm
    z_score = norm.ppf(1 - p_value)          # approximate Z from one-tail p
    effect_size_r = abs(z_score) / np.sqrt(n)

    sig = "***" if p_value < 0.001 else \
          "**"  if p_value < 0.01  else \
          "*"   if p_value < 0.05  else "n.s."

    print(f"\n{'='*60}")
    print(f"  {name_a}  vs.  {name_b}")
    print(f"{'='*60}")
    print(f"  N pairs          : {n}")
    print(f"  Non-zero diffs   : {non_zero}")
    print(f"  MAE {name_a:<20}: {np.mean(errors_a):.4f}")
    print(f"  MAE {name_b:<20}: {np.mean(errors_b):.4f}")
    print(f"  Wilcoxon W       : {stat:.1f}")
    print(f"  p-value (1-tail) : {p_value:.6f}  {sig}")
    print(f"  Effect size r    : {effect_size_r:.4f}")
    print(f"  Interpretation   : {'Statistically significant' if p_value < 0.05 else 'NOT significant'}")

    return {
        "comparison": f"{name_a} vs {name_b}",
        "n": n,
        "mae_a": round(float(np.mean(errors_a)), 4),
        "mae_b": round(float(np.mean(errors_b)), 4),
        "W": float(stat),
        "p_value": float(p_value),
        "significance": sig,
        "effect_size_r": round(effect_size_r, 4),
    }


# ─────────────────────────────────────────────
# GRANULARITY ANALYSIS
# ─────────────────────────────────────────────
def granularity_analysis(instructor_scores: np.ndarray):
    """
    Counts how many instructor scores are NOT multiples of 0.5
    (i.e., scores like 0.25, 0.75, 1.25, 1.75 ... that the model
    can never match exactly due to its 0.5-step output vocabulary).
    """
    n = len(instructor_scores)
    # A score is a "half-step" value if score % 0.5 == 0 (0, 0.5, 1.0, 1.5 ...)
    # A score is an "odd quarter" if score % 0.5 != 0 (0.25, 0.75, 1.25 ...)
    odd_quarters = np.array([s for s in instructor_scores
                              if round(s * 4) % 2 != 0])   # multiples of 0.25 but not 0.5
    n_odd = len(odd_quarters)
    pct   = 100 * n_odd / n

    print(f"\n{'='*60}")
    print(f"  SCORE GRANULARITY CEILING EFFECT ANALYSIS")
    print(f"{'='*60}")
    print(f"  Total test records          : {n}")
    print(f"  Instructor scores not in    : {n_odd} ({pct:.1f}%)")
    print(f"  model's 0.5-step vocabulary")
    print(f"  (scores like 0.25, 0.75 …)")
    print(f"  → Exact match is structurally impossible for these {n_odd} records")
    print(f"  → True exact-match ceiling  : {100*(n-n_odd)/n:.1f}% (if perfect on all others)")
    print(f"\n  Odd-quarter score distribution:")
    unique, counts = np.unique(odd_quarters, return_counts=True)
    for v, c in zip(unique, counts):
        print(f"    {v:.2f}  →  {c} records")

    return {"n_total": n, "n_odd_quarter": int(n_odd), "pct_odd_quarter": round(pct, 1)}


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*60)
    print("  LOADING DATA")
    print("="*60)

    # Fine-tuned model
    instr_ft, pred_ft = load_finetuned(FT_PATH)
    print(f"  Fine-tuned 0.8B : {len(pred_ft)} records loaded")

    # API models — load instructor scores from GPT file (same across all API files)
    instr_gpt,  pred_gpt    = load_api_grades(GPT_PATH)
    instr_gem,  pred_gemini = load_api_grades(GEMINI_PATH)
    instr_ds,   pred_ds     = load_api_grades(DS_PATH)
    print(f"  GPT-5.2         : {len(pred_gpt)} records loaded")
    print(f"  Gemini-3.1-Pro  : {len(pred_gemini)} records loaded")
    print(f"  DeepSeek-V3.2   : {len(pred_ds)} records loaded")

    # ── VERIFY RECORD COUNTS MATCH ──────────────────────────────
    counts = {
        "FT-0.8B": len(pred_ft),
        "GPT":     len(pred_gpt),
        "Gemini":  len(pred_gemini),
        "DeepSeek":len(pred_ds),
    }
    if len(set(counts.values())) != 1:
        print(f"\n⚠️  WARNING: Record counts differ across files: {counts}")
        print("    The test will run on the minimum common length.")
        n_min = min(counts.values())
        pred_ft      = pred_ft[:n_min]
        instr_ft     = instr_ft[:n_min]
        pred_gpt     = pred_gpt[:n_min]
        pred_gemini  = pred_gemini[:n_min]
        pred_ds      = pred_ds[:n_min]
        instr_gpt    = instr_gpt[:n_min]
    else:
        print(f"\n  ✅ All files have {counts['FT-0.8B']} records — aligned.")

    # ── COMPUTE ABSOLUTE ERRORS ──────────────────────────────────
    err_ft     = np.abs(pred_ft     - instr_ft)
    err_gpt    = np.abs(pred_gpt    - instr_gpt)
    err_gemini = np.abs(pred_gemini - instr_gem)
    err_ds     = np.abs(pred_ds     - instr_ds)

    print(f"\n  Observed MAEs:")
    print(f"    Qwen3.5-0.8B (fine-tuned) : {np.mean(err_ft):.4f}")
    print(f"    GPT-5.2                   : {np.mean(err_gpt):.4f}")
    print(f"    Gemini-3.1-Pro            : {np.mean(err_gemini):.4f}")
    print(f"    DeepSeek-V3.2             : {np.mean(err_ds):.4f}")

    # ── WILCOXON TESTS ───────────────────────────────────────────
    print("\n\n" + "="*60)
    print("  WILCOXON SIGNED-RANK TESTS")
    print("  H0: Fine-tuned 0.8B errors = API errors")
    print("  H1: Fine-tuned 0.8B errors < API errors  (one-sided)")
    print("="*60)

    results = []
    results.append(run_wilcoxon(err_ft, err_gpt,
                                "Qwen3.5-0.8B (FT)", "GPT-5.2"))
    results.append(run_wilcoxon(err_ft, err_gemini,
                                "Qwen3.5-0.8B (FT)", "Gemini-3.1-Pro"))
    results.append(run_wilcoxon(err_ft, err_ds,
                                "Qwen3.5-0.8B (FT)", "DeepSeek-V3.2"))

    # ── GRANULARITY ANALYSIS ─────────────────────────────────────
    gran = granularity_analysis(instr_ft)

    # ── PAPER-READY SUMMARY TABLE ────────────────────────────────
    print("\n\n" + "="*60)
    print("  PAPER-READY SUMMARY TABLE")
    print("="*60)
    print(f"\n{'Comparison':<40} {'MAE(FT)':<10} {'MAE(API)':<10} "
          f"{'W':<10} {'p-value':<12} {'Sig':<6} {'r':<8}")
    print("-"*96)
    for r in results:
        name = r['comparison'].replace("Qwen3.5-0.8B (FT) vs ", "vs ")
        print(f"  {name:<38} {r['mae_a']:<10.4f} {r['mae_b']:<10.4f} "
              f"{r['W']:<10.1f} {r['p_value']:<12.6f} {r['significance']:<6} {r['effect_size_r']:<8.4f}")

    print(f"\n  Significance codes: *** p<0.001 | ** p<0.01 | * p<0.05 | n.s. not significant")

    # ── GRANULARITY SUMMARY ──────────────────────────────────────
    print(f"\n\n  GRANULARITY CEILING EFFECT SUMMARY")
    print(f"  {gran['n_odd_quarter']}/{gran['n_total']} instructor scores ({gran['pct_odd_quarter']}%) "
          f"use 0.25-step values outside the model's 0.5-step vocabulary.")
    print(f"  → Exact match is structurally impossible for these records regardless of model quality.")
    print(f"  → MAE remains the appropriate primary metric.\n")

    # ── SAVE RESULTS ─────────────────────────────────────────────
    out_path = BASE / "Data/results/wilcoxon_results.json"
    output = {
        "wilcoxon_tests": results,
        "granularity_analysis": gran,
        "notes": (
            "One-sided Wilcoxon signed-rank test. "
            "H1: Fine-tuned 0.8B absolute errors are stochastically smaller than API errors. "
            "Effect size r = |Z| / sqrt(N). "
            "Granularity ceiling: instructor uses 0.25-step scoring; model predicts in 0.5 steps."
        )
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"  Results saved to: {out_path}")


if __name__ == "__main__":
    main()
