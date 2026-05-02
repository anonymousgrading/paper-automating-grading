"""
Colab Notebook: Qwen2.5-7B-Instruct (GENERAL, Non-Code) — Zero-Shot + Fine-tuned
===================================================================================
Tests whether fine-tuning a general (non-code) model with Phase 3-4 data improves it.

Structure:
  PART A — Zero-Shot Baseline (Cells 1-2)
  PART B — Fine-Tuning + Inference (Cells 3-9) — requires Restart Session between 7 and 8

Copy each cell section into a separate Colab cell.
"""


# ==============================================================================
# CELL 1: Install for Zero-Shot Test (NO Unsloth)
# ==============================================================================
# !pip install transformers peft accelerate bitsandbytes scipy --quiet


# ==============================================================================
# CELL 2: Zero-Shot Baseline — Qwen2.5-7B-Instruct (General)
# ==============================================================================
import json
import re
import gc
import torch
import numpy as np
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = "/content/drive/MyDrive/DocEljadida/AutomatingGradding/Paper/AutomatedGrading"
TEST_FILE = f"{DRIVE_BASE}/finetune/test.jsonl"
RESULTS_DIR = f"{DRIVE_BASE}/results"
import os
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_jsonl(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records

# Load GENERAL model (NOT Coder — this is the control experiment)
print("Loading Qwen2.5-7B-Instruct (GENERAL, non-code)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",           # <-- GENERAL (not Coder!)
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
model.eval()
gc.collect()
print(f"General model loaded. GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# --- Inference ---
test_data = load_jsonl(TEST_FILE)
print(f"\nTest records: {len(test_data)}")

predictions = []
errors = []

for i, record in enumerate(test_data):
    instruction = record['instruction']
    expected = record['output']

    messages = [{"role": "user", "content": instruction}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024).to("cuda")

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)

    input_len = inputs["input_ids"].shape[-1]
    response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

    try:
        predicted_score = json.loads(response)["total_score"]
    except (json.JSONDecodeError, KeyError):
        clean = re.sub(r'```json\s*', '', response)
        clean = re.sub(r'```\s*', '', clean).strip()
        try:
            predicted_score = json.loads(clean)["total_score"]
        except:
            match = re.search(r'[\d.]+', response)
            if match:
                predicted_score = float(match.group())
            else:
                predicted_score = None
                errors.append({"index": i, "response": response})

    expected_score = json.loads(expected)["total_score"]
    predictions.append({
        "index": i,
        "expected_score": expected_score,
        "predicted_score": predicted_score,
        "raw_response": response,
    })

    if (i + 1) % 25 == 0:
        print(f"  Processed {i+1}/{len(test_data)} records...")
    if (i + 1) % 50 == 0:
        torch.cuda.empty_cache()

print(f"\nDone: {len(predictions)} predictions, {len(errors)} parse errors")

# Save
with open(f"{RESULTS_DIR}/qwen_general_baseline_predictions.json", 'w') as f:
    json.dump(predictions, f, indent=2)

# --- Evaluation ---
valid = [(p['expected_score'], p['predicted_score'])
         for p in predictions if p['predicted_score'] is not None]
expected_arr = np.array([v[0] for v in valid])
predicted_arr = np.array([v[1] for v in valid])

mae = np.mean(np.abs(expected_arr - predicted_arr))
exact = np.mean(expected_arr == predicted_arr) * 100
within_05 = np.mean(np.abs(expected_arr - predicted_arr) <= 0.5) * 100
within_10 = np.mean(np.abs(expected_arr - predicted_arr) <= 1.0) * 100
rmse = np.sqrt(np.mean((expected_arr - predicted_arr) ** 2))
r, p_val = stats.pearsonr(expected_arr, predicted_arr) if len(valid) > 2 else (None, None)

print(f"\n{'=' * 70}")
print(f"  Qwen2.5-7B-Instruct (GENERAL) — Zero-Shot Baseline — Exam 4")
print(f"{'=' * 70}")
print(f"  Valid: {len(valid)}/{len(predictions)}, Parse errors: {len(errors)}")
print(f"\n  MAE:          {mae:.4f}")
print(f"  Exact Match:  {exact:.1f}%")
print(f"  Within +/-0.5: {within_05:.1f}%")
print(f"  Within +/-1.0: {within_10:.1f}%")
if r: print(f"  Pearson r:    {r:.4f} (p={p_val:.4e})")
print(f"  RMSE:         {rmse:.4f}")
print(f"\n  Predicted mean: {predicted_arr.mean():.3f}, Expected mean: {expected_arr.mean():.3f}")

print(f"\n{'=' * 70}")
print(f"  COMPARISON: General vs Coder vs API Models")
print(f"{'=' * 70}")
print(f"  {'Model':<30} {'MAE':>8} {'Exact':>8} {'+-0.5':>8} {'+-1.0':>8}")
print(f"  {'Qwen General (zero-shot)':<30} {mae:>8.4f} {exact:>7.1f}% {within_05:>7.1f}% {within_10:>7.1f}%")
print(f"  {'Qwen Coder (zero-shot)':<30} {'0.4982':>8} {'33.9%':>8} {'81.5%':>8} {'87.0%':>8}")
print(f"  {'Gemini-3.1-Pro':<30} {'0.5738':>8} {'34.6%':>8} {'59.1%':>8} {'90.9%':>8}")
print(f"  {'GPT-5.2':<30} {'0.8278':>8} {'22.0%':>8} {'45.7%':>8} {'74.8%':>8}")
print(f"  {'DeepSeek-V3.2':<30} {'0.9754':>8} {'22.4%':>8} {'39.0%':>8} {'63.0%':>8}")
print(f"{'=' * 70}")

with open(f"{RESULTS_DIR}/qwen_general_baseline_evaluation.json", 'w') as f:
    json.dump({"experiment": "qwen_general_baseline", "model": "Qwen2.5-7B-Instruct",
               "n_valid": len(valid), "n_errors": len(errors),
               "mae": float(mae), "rmse": float(rmse), "exact_match_pct": float(exact),
               "within_05_pct": float(within_05), "within_10_pct": float(within_10),
               "pearson_r": float(r) if r else None}, f, indent=2)
print(f"\nSaved to: {RESULTS_DIR}/qwen_general_baseline_evaluation.json")

print(f"\nFirst 5:")
for p in predictions[:5]:
    print(f"  Exp: {p['expected_score']}, Pred: {p['predicted_score']}, Resp: {p['raw_response'][:80]}")


# =====================================================================
# ======= PART B: FINE-TUNING (Restart Session before continuing) =====
# =====================================================================


# ==============================================================================
# CELL 3: Install Unsloth for Training
# ==============================================================================
# %%capture
# !pip install unsloth
# !pip install --no-deps trl peft accelerate bitsandbytes


# ==============================================================================
# CELL 4: Configuration + Data Loading
# ==============================================================================
import json
import gc
import torch
from google.colab import drive
drive.mount('/content/drive')

EXPERIMENT = "A"   # Use the best dataset (Real + Synthetic)
DRIVE_BASE = "/content/drive/MyDrive/DocEljadida/AutomatingGradding/Paper/AutomatedGrading"
TRAIN_FILE = f"{DRIVE_BASE}/finetune/exp_{EXPERIMENT}_train.jsonl"
VAL_FILE = f"{DRIVE_BASE}/finetune/exp_{EXPERIMENT}_val.jsonl"
TEST_FILE = f"{DRIVE_BASE}/finetune/test.jsonl"
MODEL_SAVE_DIR = f"{DRIVE_BASE}/models/qwen_general_exp_{EXPERIMENT}_lora"
RESULTS_DIR = f"{DRIVE_BASE}/results"
MAX_SEQ_LENGTH = 1024

import os
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_jsonl(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records

print(f"Experiment: {EXPERIMENT}")
print(f"Train: {TRAIN_FILE}")
print(f"Test: {TEST_FILE}")


# ==============================================================================
# CELL 5: Load General Model + Apply LoRA
# ==============================================================================
from unsloth import FastLanguageModel

print("Loading Qwen2.5-7B-Instruct (GENERAL)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-7B-Instruct",   # <-- GENERAL (not Coder!)
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    dtype=None,
)

# Apply LoRA — same config as Coder experiments for fair comparison
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    max_seq_length=MAX_SEQ_LENGTH,
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
print(f"GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")


# ==============================================================================
# CELL 6: Prepare Data + Train
# ==============================================================================
from trl import SFTTrainer, SFTConfig
from datasets import Dataset

gc.collect()
torch.cuda.empty_cache()

# Load data
train_records = load_jsonl(TRAIN_FILE)
val_records = load_jsonl(VAL_FILE)

# Format for SFTTrainer
def format_record(record):
    messages = [
        {"role": "user", "content": record["instruction"]},
        {"role": "assistant", "content": record["output"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

train_dataset = Dataset.from_list([format_record(r) for r in train_records])
val_dataset = Dataset.from_list([format_record(r) for r in val_records])

total_steps = (len(train_dataset) // 16) * 3
warmup_steps = max(1, total_steps // 33)

print(f"Experiment: {EXPERIMENT}")
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
print(f"Total steps: ~{total_steps}, Warmup: {warmup_steps}")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    args=SFTConfig(
        output_dir="/content/outputs",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        fp16=True,
        bf16=False,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="no",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        seed=42,
    ),
)

print(f"\nGPU before training: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
trainer_stats = trainer.train()
print(f"\nTraining complete!")
print(f"  Final loss: {trainer_stats.training_loss:.4f}")
print(f"  Total time: {trainer_stats.metrics['train_runtime']/60:.1f} min")


# ==============================================================================
# CELL 7: Save LoRA Weights to Drive
# ==============================================================================
model.save_pretrained(MODEL_SAVE_DIR)
tokenizer.save_pretrained(MODEL_SAVE_DIR)
print(f"LoRA weights saved to: {MODEL_SAVE_DIR}")

# Save training log
log_history = trainer.state.log_history
log_file = f"{RESULTS_DIR}/qwen_general_exp_{EXPERIMENT}_training_log.json"
with open(log_file, 'w') as f:
    json.dump(log_history, f, indent=2)
print(f"Training log saved to: {log_file}")


# =====================================================================
# ============ RESTART SESSION HERE before running Cell 8 =============
# =====================================================================


# ==============================================================================
# CELL 8: Install for Inference (NO Unsloth)
# ==============================================================================
# !pip install transformers peft accelerate bitsandbytes scipy --quiet


# ==============================================================================
# CELL 9: Load General Model + LoRA + Inference + Evaluation
# ==============================================================================
import json
import re
import gc
import torch
import numpy as np
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from google.colab import drive
drive.mount('/content/drive')

EXPERIMENT = "A"
DRIVE_BASE = "/content/drive/MyDrive/DocEljadida/AutomatingGradding/Paper/AutomatedGrading"
LORA_DIR = f"{DRIVE_BASE}/models/qwen_general_exp_{EXPERIMENT}_lora"
RESULTS_DIR = f"{DRIVE_BASE}/results"
TEST_FILE = f"{DRIVE_BASE}/finetune/test.jsonl"
import os
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_jsonl(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records

# Load GENERAL base model (NOT Coder)
print("Loading Qwen2.5-7B-Instruct (GENERAL, 4-bit)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",           # <-- GENERAL (not Coder!)
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
print(f"Base loaded. GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# Load LoRA
print(f"Loading LoRA from: {LORA_DIR}")
model = PeftModel.from_pretrained(base_model, LORA_DIR)
model = model.merge_and_unload()
model.eval()
print(f"LoRA merged! GPU: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

# --- Inference ---
test_data = load_jsonl(TEST_FILE)
print(f"\nTest records: {len(test_data)}")

predictions = []
errors = []

for i, record in enumerate(test_data):
    instruction = record['instruction']
    expected = record['output']

    messages = [{"role": "user", "content": instruction}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024).to("cuda")

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)

    input_len = inputs["input_ids"].shape[-1]
    response = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()

    try:
        predicted_score = json.loads(response)["total_score"]
    except (json.JSONDecodeError, KeyError):
        clean = re.sub(r'```json\s*', '', response)
        clean = re.sub(r'```\s*', '', clean).strip()
        try:
            predicted_score = json.loads(clean)["total_score"]
        except:
            match = re.search(r'[\d.]+', response)
            if match:
                predicted_score = float(match.group())
            else:
                predicted_score = None
                errors.append({"index": i, "response": response})

    expected_score = json.loads(expected)["total_score"]
    predictions.append({
        "index": i,
        "expected_score": expected_score,
        "predicted_score": predicted_score,
        "raw_response": response,
    })

    if (i + 1) % 25 == 0:
        print(f"  Processed {i+1}/{len(test_data)} records...")
    if (i + 1) % 50 == 0:
        torch.cuda.empty_cache()

print(f"\nDone: {len(predictions)} predictions, {len(errors)} parse errors")

with open(f"{RESULTS_DIR}/qwen_general_finetuned_predictions.json", 'w') as f:
    json.dump(predictions, f, indent=2)

# --- Evaluation ---
valid = [(p['expected_score'], p['predicted_score'])
         for p in predictions if p['predicted_score'] is not None]
expected_arr = np.array([v[0] for v in valid])
predicted_arr = np.array([v[1] for v in valid])

mae = np.mean(np.abs(expected_arr - predicted_arr))
exact = np.mean(expected_arr == predicted_arr) * 100
within_05 = np.mean(np.abs(expected_arr - predicted_arr) <= 0.5) * 100
within_10 = np.mean(np.abs(expected_arr - predicted_arr) <= 1.0) * 100
rmse = np.sqrt(np.mean((expected_arr - predicted_arr) ** 2))
r, p_val = stats.pearsonr(expected_arr, predicted_arr) if len(valid) > 2 else (None, None)

print(f"\n{'=' * 70}")
print(f"  Qwen2.5-7B-Instruct (GENERAL) — Fine-Tuned (Exp {EXPERIMENT}) — Exam 4")
print(f"{'=' * 70}")
print(f"  Valid: {len(valid)}/{len(predictions)}, Parse errors: {len(errors)}")
print(f"\n  MAE:          {mae:.4f}")
print(f"  Exact Match:  {exact:.1f}%")
print(f"  Within +/-0.5: {within_05:.1f}%")
print(f"  Within +/-1.0: {within_10:.1f}%")
if r: print(f"  Pearson r:    {r:.4f} (p={p_val:.4e})")
print(f"  RMSE:         {rmse:.4f}")

print(f"\n{'=' * 70}")
print(f"  FULL COMPARISON TABLE")
print(f"{'=' * 70}")
print(f"  {'Model':<35} {'MAE':>8} {'Exact':>8} {'+-0.5':>8} {'+-1.0':>8}")
print(f"  {'Qwen General (fine-tuned)':<35} {mae:>8.4f} {exact:>7.1f}% {within_05:>7.1f}% {within_10:>7.1f}%")
print(f"  {'Qwen General (zero-shot)':<35} {'---':>8} {'---':>8} {'---':>8} {'---':>8}")
print(f"  {'Qwen Coder (zero-shot)':<35} {'0.4982':>8} {'33.9%':>8} {'81.5%':>8} {'87.0%':>8}")
print(f"  {'Qwen Coder (fine-tuned A)':<35} {'0.4963':>8} {'32.7%':>8} {'81.5%':>8} {'87.0%':>8}")
print(f"  {'Gemini-3.1-Pro':<35} {'0.5738':>8} {'34.6%':>8} {'59.1%':>8} {'90.9%':>8}")
print(f"  {'GPT-5.2':<35} {'0.8278':>8} {'22.0%':>8} {'45.7%':>8} {'74.8%':>8}")
print(f"  {'DeepSeek-V3.2':<35} {'0.9754':>8} {'22.4%':>8} {'39.0%':>8} {'63.0%':>8}")
print(f"{'=' * 70}")
print(f"  NOTE: Fill in 'Qwen General (zero-shot)' from Cell 2 results")
print(f"{'=' * 70}")

with open(f"{RESULTS_DIR}/qwen_general_finetuned_evaluation.json", 'w') as f:
    json.dump({"experiment": f"qwen_general_finetuned_{EXPERIMENT}", "model": "Qwen2.5-7B-Instruct + LoRA",
               "n_valid": len(valid), "n_errors": len(errors),
               "mae": float(mae), "rmse": float(rmse), "exact_match_pct": float(exact),
               "within_05_pct": float(within_05), "within_10_pct": float(within_10),
               "pearson_r": float(r) if r else None}, f, indent=2)
print(f"\nSaved to: {RESULTS_DIR}/qwen_general_finetuned_evaluation.json")
