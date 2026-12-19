import time
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import RagConfig
from src.generate import REFUSAL_TEXT, generate_answer
from src.retrieve import retrieve

app = FastAPI(title="Docs Q&A With Receipts")
CONFIG = RagConfig()

class SourceItem(BaseModel):
    id: int
    file: str
    score: float
    text: str

class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceItem]
    config: dict
    latency_ms: int

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    start = time.perf_counter()
    
    chunks = retrieve(req.question, CONFIG)
    best_score = chunks[0].score if chunks else 0.0

    if not chunks or best_score < CONFIG.min_score:
        answer = REFUSAL_TEXT
        refused = True
    else:
        gen = generate_answer(req.question, chunks, CONFIG)
        answer = gen.answer
        refused = answer.strip().lower().startswith("i don't know")

    latency_ms = round((time.perf_counter() - start) * 1000)

    return AskResponse(
        answer=answer,
        refused=refused,
        sources=[
            SourceItem(
                id=i,
                file=c.source,
                score=c.score,
                text=c.text,
            )
            for i, c in enumerate(chunks, start=1)
        ],
        config={
            "chunk_size": CONFIG.chunk_size,
            "top_k": CONFIG.top_k,
            "prompt_version": CONFIG.prompt_version,
            "min_score": CONFIG.min_score,
        },
        latency_ms=latency_ms,
    )