from dataclasses import dataclass
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import RagConfig

CHROMA_DIR = Path("chroma_db")

_MODEL_CACHE = {}

@dataclass(frozen=True)

class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    heading: str
    score: float


def _get_model(model_name):
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    
    return _MODEL_CACHE[model_name]

def retrieve(question, config, chroma_dir = CHROMA_DIR):
    model = _get_model(config.embedding_model)
    query_emb = model.encode([question]).tolist()

    client = chromadb.PersistentClient(path=str(chroma_dir))

    collection = client.get_collection(name=config.collection_name)
    result = collection.query(query_embeddings=query_emb, n_results=config.top_k, include=["documents", "metadatas", "distances"])

    chunks = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        chunks.append(
            RetrievedChunk(
                text=doc,
                source=meta["source"],
                chunk_index=meta["chunk_index"],
                heading=meta.get("heading", ""),
                score=round(1.0 - dist, 4),  # cosine similarity: higher is better
            )
        )

    return chunks
    