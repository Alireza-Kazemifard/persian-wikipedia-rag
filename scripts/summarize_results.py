"""Summarize recorded paired retrieval outcomes without GPU or API access."""
import csv
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "results/stage6/retrieval_hit_transition_counts.csv").open(encoding="utf-8-sig", newline="") as f:
    counts = {r["transition"]: int(r["count"]) for r in csv.DictReader(f)}
n = sum(counts.values())
a, b = counts["finetuned_only"], counts["base_only"]
base = (counts["both_hit"] + b) / n
fine = (counts["both_hit"] + a) / n
m = a + b
p = min(1.0, 2 * sum(comb(m, k) for k in range(min(a, b) + 1)) / 2**m)
print(f"Questions: {n}")
print(f"Base E5 Hit@3: {base:.4f}")
print(f"Fine-tuned E5 Hit@3: {fine:.4f}")
print(f"Exact two-sided McNemar p-value: {p:.5f}")
