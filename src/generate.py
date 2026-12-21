from dataclasses import dataclass
import os
from dotenv import load_dotenv
from google import genai

from src.config import RagConfig
from src.retrieve import RetrievedChunk

load_dotenv()

REFUSAL_TEXT = "I don't know the answer as per the doc"

PROMPTS = {
    "v1": """You answer questions about the FastAPI documentation.
Use ONLY the numbered context below. Cite sources like [1] or [2].
If the context does not contain the answer, reply exactly: I don't know based on the docs.

Context:
{context}

Question: {question}""",
    
    "v_weak": """Answer the user's question about FastAPI using the context below.

Context:
{context}

Question: {question}""",
}

@dataclass(frozen=True)
class GenerationResult:
    answer: str
    input_tokens: int
    output_tokens: int

def format_context(chunks):
    blocks = []

    for i, chunk in enumerate(chunks, start = 1):
        header = f"[{i}] (source: {chunk.source}"
        if chunk.heading:
            header += f" | heading: {chunk.heading}"
        header += ")"
        blocks.append(f"{header}\n{chunk.text}")
    
    return "\n\n".join(blocks)

def generate_answer(question, chunks, config, model_name = "gemini-3.5-flash-lite"):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

    template = PROMPTS[config.prompt_version]
    prompt = template.format(
        context=format_context(chunks),
        question=question,
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model = model_name, contents=prompt)
    usage = response.usage_metadata
    return GenerationResult(
        answer=(response.text or "").strip(),
        input_tokens=(usage.prompt_token_count or 0) if usage else 0,
        output_tokens=(usage.candidates_token_count or 0) if usage else 0,
    )
    



