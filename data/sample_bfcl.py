import json
import random
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)

# PRD targets: 100 simple, 100 multiple, 50 parallel, 50 parallel_multiple
TARGETS = {
    "simple": ("BFCL_v4_simple_python.json", 100),
    "multiple": ("BFCL_v4_multiple.json", 100),
    "parallel": ("BFCL_v4_parallel.json", 50),
    "parallel_multiple": ("BFCL_v4_parallel_multiple.json", 50),
}

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

sampled = []
for cat, (fname, n) in TARGETS.items():
    tasks = load_jsonl(RAW / fname)
    answers = {row["id"]: row["ground_truth"] for row in load_jsonl(RAW / f"ans_{fname}")}
    chosen = rng.sample(tasks, min(n, len(tasks)))
    for t in chosen:
        tid = t["id"]
        sampled.append({
            "task_id": tid,
            "category": cat,
            "question": t["question"],
            "function": t["function"],
            "ground_truth": answers.get(tid),
        })
    print(f"{cat:18s}: sampled {len(chosen)} / {len(tasks)}")

with open(OUT / "bfcl_sample_300_en.jsonl", "w", encoding="utf-8") as f:
    for row in sampled:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

# First 20 simple tasks for your Step 4 English pilot
pilot_20 = [r for r in sampled if r["category"] == "simple"][:20]
with open(OUT / "pilot_20_en.jsonl", "w", encoding="utf-8") as f:
    for row in pilot_20:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"\nSaved {len(sampled)} tasks -> data/processed/bfcl_sample_300_en.jsonl")
print(f"Saved {len(pilot_20)} pilot tasks -> data/processed/pilot_20_en.jsonl")
