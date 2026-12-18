import collections
import chunk
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer    

from src.chunking import load_and_chunk_docs
from src.config import RagConfig

CHROMA_DIR = Path("chroma_db")
DOCS_DIR = Path("data/docs")

def ingest_docs(config, docs_dir=DOCS_DIR, chroma_dir=CHROMA_DIR, batch_size=200):
    chunks = load_and_chunk_docs(docs_dir, config)
    print(f"Loaded {len(chunks)} chunks from {docs_dir}")

    print(f"Loading embedding model: {config.embedding_model}")
    model = SentenceTransformer(config.embedding_model)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(name=config.collection_name, metadata = {"hnsw:space": "cosine"})

    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_embs = embeddings[start : start + batch_size]

        collection.upsert(
            ids=[f"{c.source}::{c.chunk_index}" for c in batch],
            documents=[c.text for c in batch],
            embeddings=batch_embs,
            metadatas=[
                {
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "heading": c.heading,
                }
                for c in batch
            ],
        )

    print(f"Stored {collection.count()} chunks in collection '{config.collection_name}'")
    return collection.count()


if __name__ == "__main__":
    ingest_docs(RagConfig())

