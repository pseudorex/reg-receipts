import json
from pathlib import Path

from src.config import RagConfig
from src.retrieve import retrieve

GOLDEN_PATH = Path("eval/golden_set.jsonl")

def load_golden(path = GOLDEN_PATH):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]

def evaluate_retrieval(config, golden_path = GOLDEN_PATH):
    rows = load_golden(golden_path)

    answerable = [r for r in  rows if not r["should_refuse"]]
    hits = 0
    rr_total = 0.0
    l1_correct = 0
    misses = []

    for row in answerable:
        chunks = retrieve(row["question"], config)
        got_files = [c.source for c in chunks]
        expected = set(row["expected_files"])

        rank = next((i + 1 for i, f in enumerate(got_files) if f in expected), None)
        if rank is not None:
            hits += 1
            rr_total += 1.0 / rank
        else:
            misses.append((row["id"], row["question"], row["expected_files"], got_files))

    # Check how well Layer 1 (min_score) alone separates answerable vs unanswerable
    for row in rows:
        chunks = retrieve(row["question"], config)
        top_score = chunks[0].score if chunks else 0.0
        l1_refused = (not chunks) or (top_score < config.min_score)
        if row["should_refuse"] == l1_refused:
            l1_correct += 1

    n = len(answerable)
    metrics = {
        "config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "min_score": config.min_score,
            "collection": config.collection_name,
        },
        "hit_rate_at_k": round(hits / n, 4),
        "mrr": round(rr_total / n, 4),
        "l1_gate_accuracy": round(l1_correct / len(rows), 4),
        "hits": hits,
        "total_answerable": n,
        "misses": misses,
    }
    return metrics


if __name__ == "__main__":
    cfg = RagConfig()
    res = evaluate_retrieval(cfg)
    print(f"\nCollection : {res['config']['collection']} (top_k={cfg.top_k}, min_score={cfg.min_score})")
    print(f"Hit Rate@{cfg.top_k}: {res['hit_rate_at_k']:.2%} ({res['hits']}/{res['total_answerable']})")
    print(f"MRR        : {res['mrr']:.4f}")
    print(f"L1 Gate Acc: {res['l1_gate_accuracy']:.2%}")

    if res["misses"]:
        print("\n--- Misses ---")
        for qid, q, exp, got in res["misses"]:
            print(f"  {qid} | {q}\n      expected: {exp}\n      got     : {got}")

