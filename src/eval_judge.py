from dataclasses import dataclass
import json
import os
import re
from dotenv import load_dotenv
from google import genai

from src.generate import format_context
from src.retrieve import RetrievedChunk

load_dotenv()

JUDGE_PROMPT = """You are a strict fact-checking judge for a RAG system.
Read the numbered Context and the Answer below.
Decide if EVERY factual claim in the Answer is directly supported by the Context.
Do NOT use your own outside knowledge.
If the Answer adds any fact not present in the Context, mark grounded as false.

Respond with ONLY valid JSON in this exact format (no extra text):
{{"grounded": true, "reason": "short one-sentence explanation"}}

Context:
{context}

Question: {question}

Answer:
{answer}"""

@dataclass(frozen=True)
class JudgeResult:
    grounded: bool
    reason: str

def _parse_judge_json(raw):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
        return JudgeResult(
            grounded=bool(data.get("grounded", False)),
            reason=str(data.get("reason", "")).strip(),
        )

    except Exception as e:
        return JudgeResult(grounded=False, reason = f"Parse Error: {e} | raw = {raw[:120]}")

def judge_faithfulness(
    question: str,
    chunks: list[RetrievedChunk],
    answer: str,
    model_name: str = "gemini-3.5-flash-lite",
) -> JudgeResult:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

    prompt = JUDGE_PROMPT.format(
        context=format_context(chunks),
        question=question,
        answer=answer,
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return _parse_judge_json(response.text or "")