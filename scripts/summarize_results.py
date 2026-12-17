"""Recalculate internal paired results from the published numeric records."""
import csv
from pathlib import Path
from math import comb, isfinite
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results" / "stage6"

def load(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200 and len({r["question_id"] for r in rows}) == 200
    return rows

def main():
    rows = load("paired_retrieval_transitions.csv")
    pairs = [(r["hit_base_e5"] == "True", r["hit_finetuned_e5"] == "True") for r in rows]
    base_only = sum(b and not f for b, f in pairs)
    ft_only = sum(f and not b for b, f in pairs)
    n = base_only + ft_only
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(base_only, ft_only) + 1)) / 2**n) if n else 1.0
    print(f"Questions: {len(rows)}")
    print(f"Base E5 Hit@3: {mean(b for b, _ in pairs):.4f}")
    print(f"Fine-tuned E5 Hit@3: {mean(f for _, f in pairs):.4f}")
    print(f"Exact two-sided McNemar p-value: {p:.5f}")
    scores = load("paired_ragas_scores_and_deltas.csv")
    assert {r['question_id'] for r in rows} == {r['question_id'] for r in scores}
    for m in ("faithfulness", "context_precision", "context_recall", "answer_relevancy"):
        values = [(float(r[m+"_base_e5"]),float(r[m+"_finetuned_e5"])) for r in scores if r[m+"_base_e5"] and r[m+"_finetuned_e5"]]
        values = [(b,f) for b,f in values if isfinite(b) and isfinite(f)]
        print(f"{m}: {mean(b for b,_ in values):.4f} -> {mean(f for _,f in values):.4f} (paired n={len(values)})")

if __name__ == "__main__": main()
