"""
Deep analysis + deduplication of synthetic data.
Produces cleaned dataset and detailed similarity report.
"""
import json
import hashlib
import statistics
import random
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)
ROOT = Path(__file__).resolve().parent.parent

# Load
syn = json.load(open(ROOT / "data/synthetic/raw_synthetic_B.json", encoding="utf-8"))
print(f"Raw synthetic records: {len(syn)}")

# Load authentic
auth = []
for e in [1, 2, 3]:
    p = ROOT / f"Data/processed/processed_exam{e}.json"
    if p.exists():
        auth.extend(json.load(open(p, encoding="utf-8")))
print(f"Authentic records: {len(auth)}")

# ── EXACT DUPLICATES ──
hashes_by_q = defaultdict(lambda: defaultdict(list))
for i, r in enumerate(syn):
    h = hashlib.md5(r["synthetic_answer"].strip().encode()).hexdigest()
    hashes_by_q[r["question_id"]][h].append(i)

# Count exact dupes per question
print("\n=== EXACT DUPLICATE ANALYSIS ===")
total_dupes = 0
total_unique = 0
dupe_indices = set()
for qid in sorted(hashes_by_q.keys()):
    q_hashes = hashes_by_q[qid]
    unique_count = len(q_hashes)
    total_count = sum(len(v) for v in q_hashes.values())
    dupe_count = total_count - unique_count
    dup_groups = sum(1 for v in q_hashes.values() if len(v) > 1)
    total_dupes += dupe_count
    total_unique += unique_count

    # Mark duplicate indices (keep first, remove rest)
    for h, indices in q_hashes.items():
        if len(indices) > 1:
            for idx in indices[1:]:
                dupe_indices.add(idx)

    if dup_groups > 0:
        print(f"  {qid}: {total_count} total, {unique_count} unique, "
              f"{dupe_count} duplicates ({dup_groups} groups)")

print(f"\nTotal duplicate records to remove: {len(dupe_indices)}")
print(f"Records after dedup: {len(syn) - len(dupe_indices)}")

# ── REMOVE EXACT DUPLICATES ──
deduped = [r for i, r in enumerate(syn) if i not in dupe_indices]
print(f"Deduplicated: {len(deduped)} records")

# ── JACCARD SIMILARITY ON DEDUPED DATA ──
print("\n=== JACCARD SIMILARITY (POST-DEDUP) ===")

def jaccard(s1, s2):
    t1, t2 = set(s1.split()), set(s2.split())
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / len(t1 | t2)

per_q_stats = {}
all_high = 0
all_pairs = 0

for qid in sorted(set(r["question_id"] for r in deduped)):
    answers = [r["synthetic_answer"] for r in deduped if r["question_id"] == qid]
    sims = []
    high_count = 0
    for i in range(len(answers)):
        for j in range(i + 1, len(answers)):
            s = jaccard(answers[i], answers[j])
            sims.append(s)
            if s > 0.8:
                high_count += 1

    all_high += high_count
    all_pairs += len(sims)

    if sims:
        per_q_stats[qid] = {
            "mean": statistics.mean(sims),
            "max": max(sims),
            "high_pairs": high_count,
            "total_pairs": len(sims),
        }
        if high_count > 0:
            print(f"  {qid}: mean={statistics.mean(sims):.3f}, max={max(sims):.3f}, "
                  f"high_sim_pairs={high_count}/{len(sims)} "
                  f"({high_count/len(sims)*100:.1f}%)")

high_pct = all_high/all_pairs*100 if all_pairs > 0 else 0
print(f"\nPost-dedup high similarity (>0.8): {all_high}/{all_pairs} ({high_pct:.1f}%)")

# ── AUTHENTIC vs SYNTHETIC COMPARISON ──
print("\n=== AUTHENTIC vs SYNTHETIC LENGTH COMPARISON ===")

auth_lens = [len(r.get("student_answer", "")) for r in auth if isinstance(r.get("student_answer"), str)]
syn_lens = [len(r["synthetic_answer"]) for r in deduped]

print(f"{'Metric':<20} {'Authentic':>12} {'Synthetic':>12} {'Ratio':>8}")
print(f"{'Count':<20} {len(auth_lens):>12} {len(syn_lens):>12}")
print(f"{'Mean':<20} {statistics.mean(auth_lens):>12.1f} {statistics.mean(syn_lens):>12.1f} "
      f"{statistics.mean(syn_lens)/statistics.mean(auth_lens):>8.2f}")
print(f"{'Median':<20} {statistics.median(auth_lens):>12.1f} {statistics.median(syn_lens):>12.1f}")
print(f"{'Stdev':<20} {statistics.stdev(auth_lens):>12.1f} {statistics.stdev(syn_lens):>12.1f}")
print(f"{'Min':<20} {min(auth_lens):>12} {min(syn_lens):>12}")
print(f"{'Max':<20} {max(auth_lens):>12} {max(syn_lens):>12}")

# Per-question comparison
print("\n=== PER-QUESTION LENGTH (COMMON QUESTIONS) ===")
auth_by_q = defaultdict(list)
for r in auth:
    qid = r.get("question_id", "")
    ans = r.get("student_answer", "")
    if isinstance(ans, str):
        auth_by_q[qid].append(len(ans))

syn_by_q = defaultdict(list)
for r in deduped:
    syn_by_q[r["question_id"]].append(len(r["synthetic_answer"]))

common = sorted(set(auth_by_q.keys()) & set(syn_by_q.keys()))
print(f"Common questions: {len(common)}")
print(f"{'Question':<15} {'Auth Mean':>10} {'Syn Mean':>10} {'Auth N':>8} {'Syn N':>8} {'Ratio':>8}")
for qid in common[:15]:
    am = statistics.mean(auth_by_q[qid])
    sm = statistics.mean(syn_by_q[qid])
    ratio = sm / am if am > 0 else 0
    print(f"{qid:<15} {am:>10.1f} {sm:>10.1f} {len(auth_by_q[qid]):>8} {len(syn_by_q[qid]):>8} {ratio:>8.2f}")

# ── SAVE DEDUPLICATED DATA ──
dedup_path = ROOT / "data/synthetic/synthetic_deduped_B.json"
with open(dedup_path, "w", encoding="utf-8") as f:
    json.dump(deduped, f, ensure_ascii=False, indent=2)
print(f"\nSaved deduplicated data: {dedup_path}")
print(f"  Before: {len(syn)} records")
print(f"  After:  {len(deduped)} records")
print(f"  Removed: {len(syn) - len(deduped)} exact duplicates")

# Per-question count after dedup
print("\n=== POST-DEDUP PER-QUESTION COUNTS ===")
post_dedup_counts = Counter(r["question_id"] for r in deduped)
for qid in sorted(post_dedup_counts.keys()):
    orig = 60
    now = post_dedup_counts[qid]
    pct = (orig - now) / orig * 100
    flag = " ***" if pct > 20 else ""
    print(f"  {qid}: {now}/60 ({pct:.0f}% removed){flag}")

# ── UPDATE VALIDATION SUMMARY ──
summary = {
    "pre_dedup": {
        "total": len(syn),
        "exact_duplicate_records": len(dupe_indices),
        "exact_duplicate_groups": sum(1 for qid in hashes_by_q for h in hashes_by_q[qid] if len(hashes_by_q[qid][h]) > 1),
    },
    "post_dedup": {
        "total": len(deduped),
        "per_question_min": min(post_dedup_counts.values()),
        "per_question_max": max(post_dedup_counts.values()),
        "per_question_mean": round(statistics.mean(post_dedup_counts.values()), 1),
        "high_sim_pairs": all_high,
        "total_pairs": all_pairs,
        "high_sim_pct": round(high_pct, 2),
        "mean_intra_q_sim": round(statistics.mean([s["mean"] for s in per_q_stats.values()]), 3),
    },
    "comparison": {
        "authentic_count": len(auth_lens),
        "synthetic_count": len(syn_lens),
        "auth_mean_length": round(statistics.mean(auth_lens), 1),
        "syn_mean_length": round(statistics.mean(syn_lens), 1),
        "length_ratio": round(statistics.mean(syn_lens) / statistics.mean(auth_lens), 2),
        "common_questions": len(common),
    },
    "human_sample": {
        "size": 78,
        "pct": 5.0,
    }
}

sum_path = ROOT / "data/validation/validation_summary.json"
with open(sum_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\nUpdated summary: {sum_path}")
