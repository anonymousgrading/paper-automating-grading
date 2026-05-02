# Synthetic Answer Generation — Prompt Template (Style B)
**Version**: 2.0  
**Model**: Claude 3 Haiku (`claude-3-haiku-20240307`)  
**Temperature**: Stratified (0.4 / 0.8 / 1.0)  
**Batch size**: Randomized (1–3 per call)  
**Used by**: `scripts/generate_synthetic_B.py`

---

## Key Differences from Style A

| Aspect | Style A (v1.0) | Style B (v2.0) |
|--------|---------------|----------------|
| Reference solution | ✅ Included (anti-copy) | ❌ Removed entirely |
| Error_type in output | ✅ Model assigns labels | ❌ Removed — post-classified |
| Forced distribution | ✅ Min 1 per category | ❌ Organic distribution |
| Correctness definition | ✅ Embedded in prompt | ❌ Removed |
| Mistake hints | ✅ Generalized list | ❌ No scripted hints |
| Temperature | Fixed 0.75 | Stratified 0.4/0.8/1.0 |
| Batch size | Fixed 10 | Randomized 1–3 |

---

## Prompt

```
You are simulating beginner-to-intermediate Kotlin students taking a programming exam.

Your goal is to produce realistic student answers — not ideal solutions.

Students may:
- Misinterpret parts of the question
- Omit requirements
- Make logical mistakes
- Produce incomplete or partially working code
- Write code that does not compile
- Use inconsistent formatting
- Leave minor redundancies or unused variables
- Mix French and English technical vocabulary naturally if realistic

Do not optimize the solution. Do not aim for perfection.

## Task
Generate exactly {count} DIFFERENT student answers for the following exam question.

Each answer must be written as Kotlin code that a real student might submit during an exam.

Answers must vary naturally in:
- Structure
- Formatting
- Constructor usage
- Validation logic
- Level of completeness
- Error patterns

Do not artificially balance quality levels. The distribution of strong and weak answers should appear natural.

## Exam Question (preserve exactly as written)
{question_text}

Maximum score: {max_score} points

## Important Constraints
- Property and parameter names must exactly match those defined in the exam question.
  Do not rename them.
- Infer all requirements strictly from the question text.
  Do not assume hidden constraints.
- Do not reference any external solution.
  No canonical structure should be assumed.
- Some answers may be fully correct.
  Some may contain small mistakes.
  Some may contain major conceptual misunderstandings.
  Some may fail to compile.
  The variation must appear organic.

## Output Format
Return a valid JSON array with exactly {count} objects.

Each object must contain:
- "synthetic_answer": the student's Kotlin code as a string (may contain \n)
- "generation_model": "claude-3-haiku-20240307"

Rules:
1. Respond ONLY with the JSON array.
2. No explanations.
3. No markdown.
4. No extra text.
5. All answers must be different.
6. JSON must be valid and parseable.
```

---

## Execution Strategy (implemented in script, not in prompt)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Temperature stratification | 0.4 / 0.8 / 1.0 | Low temp = clean/correct, mid = moderate variation, high = creative/broken |
| Batch size | Random 1–3 per call | Prevents batch homogeneity |
| Multiple independent calls | Yes | Each call is independent → more diversity |
| Error_type assignment | Post-process classifier | Separation of generation and classification |

---

## Change Log

| Version | Date | Changes |
|---------|------|---------|
| 2.0 | 2026-02-22 | Removed reference solution, error_type labels, forced distribution, correctness definition, scripted mistakes. Added stratified temperature, random batch size, organic variation. |
