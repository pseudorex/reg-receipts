from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

from src.config import RagConfig
from src.eval_judge import judge_faithfulness
from src.eval_retrieval import GOLDEN_PATH, load_golden
from src.experiments import EXPERIMENTS, ensure_ingested
from src.generate import REFUSAL_TEXT, generate_answer
from src.retrieve import retrieve

REPORTS_DIR = Path("eval/reports")
CITATION_RE = re.compile(r"\[\d+\]")

def _retry_call(fn, *args, retries=4, base_wait=10):
    for attempt in range(retries):
        try:
            return fn(*args)
        except Exception as exc:
            msg = str(exc)
            if ("429" in msg or "503" in msg or "UNAVAILABLE" in msg) and attempt < retries - 1:
                wait = base_wait * (attempt + 1)
                print(f"    (API busy — retrying in {wait}s...)")
                time.sleep(wait)
            else:
                raise


def run_eval(name: str, config: RagConfig, golden_path: Path = GOLDEN_PATH) -> dict:
    ensure_ingested(config)
    rows = load_golden(golden_path)

    hits = 0
    rr_total = 0.0
    n_answerable = 0

    refusal_correct = 0
    ans_answered = 0
    unans_refused = 0
    n_unanswerable = 0

    n_generated_answers = 0
    cited_count = 0
    faithful_count = 0

    total_latency_ms = 0
    total_input_tokens = 0
    total_output_tokens = 0
    details = []

    print(f"\n=== EVAL: {name} | {config.collection_name} (top_k={config.top_k}, min_score={config.min_score}, prompt={config.prompt_version}) ===")

    for row in rows:
        q = row["question"]
        should_refuse = row["should_refuse"]
        expected = set(row["expected_files"])

        start = time.perf_counter()
        chunks = retrieve(q, config)
        got_files = [c.source for c in chunks]
        top_score = chunks[0].score if chunks else 0.0

        # Retrieval metrics (answerable questions only)
        if not should_refuse:
            n_answerable += 1
            rank = next((i + 1 for i, f in enumerate(got_files) if f in expected), None)
            if rank is not None:
                hits += 1
                rr_total += 1.0 / rank
        else:
            n_unanswerable += 1

        # Two-layer refusal (same logic as src/app.py)
        if not chunks or top_score < config.min_score:
            answer = REFUSAL_TEXT
            refused = True
            in_tok = 0
            out_tok = 0
        else:
            gen = _retry_call(generate_answer, q, chunks, config)
            answer = gen.answer
            refused = answer.strip().lower().startswith("i don't know")
            in_tok = gen.input_tokens
            out_tok = gen.output_tokens
            time.sleep(4.5)  # gentle pause for Gemini free tier

        latency_ms = round((time.perf_counter() - start) * 1000)
        total_latency_ms += latency_ms
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        # Refusal accuracy
        if refused == should_refuse:
            refusal_correct += 1
        if not should_refuse and not refused:
            ans_answered += 1
        if should_refuse and refused:
            unans_refused += 1

        # Citation & faithfulness checks (non-refused answers only)
        has_citation = None
        grounded = None
        judge_reason = ""

        if not refused:
            n_generated_answers += 1
            has_citation = bool(CITATION_RE.search(answer))
            if has_citation:
                cited_count += 1

            verdict = _retry_call(judge_faithfulness, q, chunks, answer)
            grounded = verdict.grounded
            judge_reason = verdict.reason
            if grounded:
                faithful_count += 1
            time.sleep(1.5)

        status = "OK" if refused == should_refuse else "WRONG"
        tag = "REFUSED" if refused else f"ANS(cite={has_citation}, faithful={grounded})"
        print(f"  [{status:<5}] {row['id']} | {tag:<30} | score={top_score:.3f} | {q[:45]}")

        details.append({
            "id": row["id"],
            "question": q,
            "should_refuse": should_refuse,
            "refused": refused,
            "top_score": top_score,
            "retrieved_files": got_files,
            "has_citation": has_citation,
            "grounded": grounded,
            "judge_reason": judge_reason,
            "latency_ms": latency_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "answer": answer,
        })

    n_total = len(rows)
    report = {
        "name": name,
        "ts": datetime.now(timezone.utc).isoformat(),
        "config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "embedding_model": config.embedding_model,
            "prompt_version": config.prompt_version,
            "min_score": config.min_score,
        },
        "metrics": {
            "hit_rate_at_k": round(hits / n_answerable, 4) if n_answerable else 0.0,
            "mrr": round(rr_total / n_answerable, 4) if n_answerable else 0.0,
            "refusal_accuracy": round(refusal_correct / n_total, 4) if n_total else 0.0,
            "answerable_answered_rate": round(ans_answered / n_answerable, 4) if n_answerable else 0.0,
            "unanswerable_refused_rate": round(unans_refused / n_unanswerable, 4) if n_unanswerable else 0.0,
            "citation_rate": round(cited_count / n_generated_answers, 4) if n_generated_answers else 0.0,
            "faithfulness_rate": round(faithful_count / n_generated_answers, 4) if n_generated_answers else 0.0,
            "avg_latency_ms": round(total_latency_ms / n_total) if n_total else 0,
            "avg_input_tokens": round(total_input_tokens / n_total) if n_total else 0,
            "total_input_tokens": total_input_tokens,
        },
        "details": details,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"{name}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    m = report["metrics"]
    print(f"\n--- SUMMARY: {name} (saved to {out_path}) ---")
    print(f"  Hit Rate@{config.top_k}      : {m['hit_rate_at_k']:.2%}")
    print(f"  MRR             : {m['mrr']:.4f}")
    print(f"  Refusal Accuracy: {m['refusal_accuracy']:.2%} (answered {ans_answered}/{n_answerable}, refused {unans_refused}/{n_unanswerable})")
    print(f"  Citation Rate   : {m['citation_rate']:.2%}")
    print(f"  Faithfulness    : {m['faithfulness_rate']:.2%}")
    print(f"  Avg Latency     : {m['avg_latency_ms']} ms")
    print(f"  Avg Input Tokens: {m['avg_input_tokens']} (total: {m['total_input_tokens']})")
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        print("Usage: python -m src.eval_run <name>")
        print("Available:", ", ".join(EXPERIMENTS))
        raise SystemExit(1)
    name = sys.argv[1]
    run_eval(name, EXPERIMENTS[name])