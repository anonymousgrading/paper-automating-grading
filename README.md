# Automated Grading Pipeline for Programming Examinations

> Reproducibility repository for the paper:
> **"Multi-Model LLM Grading and Synthetic Data Augmentation for Automated
> Programming Assessment: An End-to-End Pipeline with Lightweight Model Fine-Tuning"**
> *(Under Review)*

---

## Pipeline Overview

```
Phase 1  ->  Data Collection & Preprocessing
Phase 2  ->  Synthetic Answer Generation     (Claude 3 Haiku)
Phase 3  ->  Multi-Model Consensus Grading   (GPT + Gemini + DeepSeek)
             + Blind Instructor Arbitration  (Tier 3: 168 cases)
Phase 4  ->  Model Benchmarking              (held-out Exam 4, N=254)
Phase 5  ->  LoRA Fine-Tuning                (0.8B, 3.8B, 7B models)
```

---

## Repository Structure

```
paper-automating-grading-repo/
|
+-- scripts/
|   +-- phase1_preprocess.py
|   +-- phase2_generate_synthetic.py
|   +-- phase2_validate_synthetic.py
|   +-- phase3_grade_synthetic.py
|   +-- phase3_arbitrate_grades.py
|   +-- phase3_human_alignment.py
|   +-- phase3_merge_grades.py
|   +-- phase4_benchmark.py
|   +-- rubric_vs_norubric_experiment.py
|   +-- phase5_normalize_data.py
|   +-- phase5_prepare_finetune_data.py
|   +-- phase5_finetune_colab.py
|   +-- evaluate_wilcoxon.py
|   +-- grading_providers.py
|
+-- prompts/
|   +-- grading_prompt_norubric.md       # NO_RUBRIC prompt (used in Phases 3-4)
|   +-- synthetic_generation_prompt.md  # Strategy B prompt (Phase 2)
|
+-- configs/
|   +-- finetune_config_0.8B.json       # Qwen3.5-0.8B  (primary result)
|   +-- finetune_config_3.8B.json       # Phi-3.5-mini
|   +-- finetune_config_7B.json         # Qwen2.5-Coder-7B
|
+-- data/
|   +-- train/                          # Authentic graded answers (Exams 1-3, N=461)
|   +-- test/
|   |   +-- processed_exam4.json        # Held-out test set (N=254)
|   +-- synthetic/
|   |   +-- synthetic_answers_1133.json # AI-generated corpus (Phase 2 output)
|   +-- grading/
|   |   +-- raw_grades_gpt.json         # GPT raw grades for 1,133 answers
|   |   +-- raw_grades_gemini.json      # Gemini raw grades
|   |   +-- raw_grades_deepseek.json    # DeepSeek raw grades
|   |   +-- consensus_grades_final.json # Final consensus labels (Phase 3 output)
|   |   +-- tier2_tier3_disagreements.json
|   |   +-- rubric_experiment/
|   |       +-- no_rubric_results.json
|   |       +-- with_rubric_results.json
|   |       +-- comparison_summary.json
|   +-- human_review/
|   |   +-- tier3_cases_168.json        # 168 high-uncertainty cases
|   |   +-- instructor_annotations_168.json  # Blind instructor scores
|   +-- finetune/
|       +-- exp_A_train.jsonl           # Training set in chat format (1,445 records)
|       +-- exp_A_val.jsonl             # Validation set
|       +-- test.jsonl                  # Test set in chat format
|
+-- interface/
|   +-- blind_grading_server.py         # Local Flask server (no internet needed)
|   +-- review_ui.html                  # Instructor grading UI
|
+-- logs/                               # Execution logs proving pipeline timeline
|   +-- phase1_preprocess.log           # Feb 2026
|   +-- phase2_generate_synthetic.log   # Feb 2026
|   +-- phase3_grade_synthetic.log      # Mar 2026
|   +-- phase3_arbitrate.log            # Mar 2026
|   +-- phase3_rubric_experiment.log    # Mar 2026
|   +-- phase4_benchmark_exam4.log      # Mar 2026
|   +-- phase3_rubric_experiment_n50.log # Apr 2026
|
+-- requirements.txt
+-- README.md
+-- LICENSE
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set API keys (Phases 2, 3, 4 only — not needed for inference)
```bash
set OPENAI_API_KEY=your_key_here
set GOOGLE_API_KEY=your_key_here
set ANTHROPIC_API_KEY=your_key_here
```

### 3. Run the pipeline

```bash
# Phase 1 — Preprocess raw exam data
python scripts/phase1_preprocess.py

# Phase 2 — Generate synthetic answers
python scripts/phase2_generate_synthetic.py

# Phase 3 — Grade with 3 LLMs + resolve disagreements
python scripts/phase3_grade_synthetic.py
python scripts/phase3_arbitrate_grades.py

# Phase 3 — Launch blind grading interface (Tier 3 cases)
python interface/blind_grading_server.py
# Open http://localhost:5000

# Phase 4 — Benchmark all models on held-out test set
python scripts/phase4_benchmark.py

# Phase 5 — Fine-tune (Google Colab recommended)
# Upload scripts/phase5_finetune_colab.py to Colab
# Select config from configs/finetune_config_0.8B.json
```

---

## Data Description

| Path | Records | Description |
|------|---------|-------------|
| `data/train/` | 461 | Authentic instructor-graded answers (Exams 1-3) |
| `data/synthetic/synthetic_answers_1133.json` | 1,133 | AI-generated synthetic corpus |
| `data/grading/raw_grades_*.json` | 1,133 each | Raw API responses per model |
| `data/grading/consensus_grades_final.json` | 1,133 | Final consensus training labels |
| `data/human_review/instructor_annotations_168.json` | 168 | Blind instructor Tier 3 scores |
| `data/test/processed_exam4.json` | 254 | Held-out evaluation set |
| `data/finetune/exp_A_train.jsonl` | 1,445 | Fine-tuning training set (chat format) |

---

## Execution Logs

The `logs/` directory contains representative logs from each pipeline phase,
with timestamps proving the sequential execution timeline (Feb–Apr 2026).

---

## Fine-Tuned Model

The fine-tuned Qwen3.5-0.8B model will be released on HuggingFace upon paper acceptance.

---

## Citation

```bibtex
@article{anonymous2025grading,
  title={Multi-Model LLM Grading and Synthetic Data Augmentation for Automated
         Programming Assessment: An End-to-End Pipeline with Lightweight Model Fine-Tuning},
  author={Anonymous},
  journal={Under Review},
  year={2025}
}
```

---

## License

MIT License — see LICENSE file.
