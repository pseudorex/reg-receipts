from dataclasses import dataclass

@dataclass(frozen=True)
class RagConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 4
    embedding_model: str = "all-MiniLM-L6-v2"
    prompt_version: str = "v1"
    min_score: float = 0.35

    @property
    def collection_name(self) -> str:
        model_slug = self.embedding_model.replace("/", "_").replace("-", "_")
        return f"fastapi_c{self.chunk_size}_o{self.chunk_overlap}_{model_slug}"
        