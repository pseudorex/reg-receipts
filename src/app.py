import time
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import RagConfig
from src.generate import REFUSAL_TEXT, generate_answer
from src.retrieve import retrieve
from src.logger import log_run
from src.releases import config_from_release, get_active



app = FastAPI(title="Docs Q&A With Receipts")

def _active_release() -> tuple[str, RagConfig]:
    active = get_active()
    if active is None:
        return "default", RagConfig()
    return active["version"], config_from_release(active)

class SourceItem(BaseModel):
    id: int
    file: str
    score: float
    text: str

class AskResponse(BaseModel):
    release_version: str
    answer: str
    refused: bool
    sources: list[SourceItem]
    config: dict
    latency_ms: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/release")
def current_release():
    active = get_active()
    if active is None:
        return {"version": "default", "config": RagConfig().__dict__}
    return active


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    start = time.perf_counter()
    version, config = _active_release()

    chunks = retrieve(req.question, config)
    best_score = chunks[0].score if chunks else 0.0

    if not chunks or best_score < config.min_score:
        input_tokens = 0
        output_tokens = 0
        answer = REFUSAL_TEXT
        refused = True
    else:
        gen = generate_answer(req.question, chunks, config)
        input_tokens = gen.input_tokens
        output_tokens = gen.output_tokens
        answer = gen.answer
        refused = answer.strip().lower().startswith("i don't know")

    latency_ms = round((time.perf_counter() - start) * 1000)

    log_run(
        question=req.question,
        config=config,
        chunks=chunks,
        refused=refused,
        answer=answer,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return AskResponse(
        release_version=version,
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
            "chunk_size": config.chunk_size,
            "top_k": config.top_k,
            "prompt_version": config.prompt_version,
            "min_score": config.min_score,
        },
        latency_ms=latency_ms,
    )