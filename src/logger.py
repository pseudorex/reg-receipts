from datetime import datetime, timezone
import json
from pathlib import Path

from src.config import RagConfig
from src.retrieve import RetrievedChunk

LOG_PATH = Path("logs/runs.jsonl")

def log_run(question, config, chunks, refused, answer, latency_ms, input_tokens, output_tokens, log_path = LOG_PATH):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "config": {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.top_k,
            "embedding_model": config.embedding_model,
            "prompt_version": config.prompt_version,
            "min_score": config.min_score,
        },
        "retrieved": [
            {"file": c.source, "score": c.score}
            for c in chunks
        ],
        "refused": refused,
        "answer": answer,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
