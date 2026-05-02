Automated Grading Dataset - README

1. Overview
   This dataset contains student answers and grading data used for research on automated grading using language models. It includes training, testing, and fine-tuning data.

---

2. Dataset Structure

data/train/
	processed_exam1.json (125 records)
	processed_exam2.json (211 records)
	processed_exam3.json (125 records)

data/test/
	processed_exam4.json (254 records)

data/finetune/
	exp_A_train.jsonl (1445 samples)
	exp_A_val.jsonl (149 samples)
	test.jsonl (254 samples)

---

3. File Format

- JSON files: contain lists of records (question, student answer, reference answer, score)
- JSONL files: each line is a separate training example (input/output format)

---

4. Usage

This dataset can be used for:

* Training grading models
* Evaluating automated scoring systems
* Fine-tuning language models

---

5. Privacy

The dataset contains student responses.
All personal information has been removed or anonymized.
The data is shared for research purposes only.

---

6. Additional Resources

Code and experiments are available in the associated GitHub repository.