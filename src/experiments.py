import sys
import time
import chromadb

from src.config import RagConfig
from src.generate import REFUSAL_TEXT, generate_answer
from src.ingest import CHROMA_DIR, ingest_docs
from src.retrieve import retrieve

QUESTIONS = [
    # 5 answerable
    "How do I declare a path parameter?",
    "How do I validate query parameters?",
    "How do I handle file uploads?",
    "How do I return a JSON response?",
    "How do I use Pydantic models in FastAPI?",
    # 5 unanswerable
    "Who won the 2018 World Cup?",
    "What is the recipe for chocolate cake?",
    "How tall is Mount Everest?",
    "Who directed the movie Inception?",
    "What is the latest version of FastAPI released today?",
]


EXPERIMENTS = {
    "baseline": RagConfig(),
    "tiny_chunks": RagConfig(chunk_size=50, chunk_overlap=10),
    "huge_chunks": RagConfig(chunk_size=3000, chunk_overlap=200),
    "no_overlap": RagConfig(chunk_overlap=0),
    "top_k_1": RagConfig(top_k=1),
    "top_k_15": RagConfig(top_k=15),
    "weak_prompt": RagConfig(prompt_version="v_weak"),
    "strict_threshold": RagConfig(min_score=0.8),
    "loose_threshold": RagConfig(min_score=0.0),
}

def ensure_ingested(config):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = [c.name for c in client.list_collections()]

    if config.collection_name not in existing:
        print(f"Collection '{config.collection_name}' missing -> ingesting...")
        ingest_docs(config)
    
def run_experiment(name):
    config = EXPERIMENTS[name]
    ensure_ingested(config)

    print(f"\n=== EXPERIMENT: {name} | {config} ===")
    for q in QUESTIONS:
        chunks = retrieve(q, config)
        top_score = chunks[0].score if chunks else 0

        if not chunks or top_score < config.min_score:
            print(f"[REFUSED-L1] score={top_score:.3f} | in=0    | Q: {q}")
            continue
    
        gen = generate_answer(q, chunks, config)
        refused = gen.answer.strip().lower().startswith("i don't know")
        tag = "REFUSED-L2" if refused else "ANSWERED  "

        preview = gen.answer.replace("\n", " ")[:90]
        print(f"[{tag}] score={top_score:.3f} | in={gen.input_tokens:<4} | Q: {q}\n    -> {preview}")
        time.sleep(2)  

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXPERIMENTS:
        print("Usage: python -m src.experiments <name>")
        print("Available:", ", ".join(EXPERIMENTS))
        raise SystemExit(1)
    run_experiment(sys.argv[1])