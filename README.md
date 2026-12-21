# Docs Q&A With Receipts

Most "chat with your docs" demos return an answer with no way to verify whether it is true. **Docs Q&A With Receipts** is a RAG API over the **FastAPI documentation** where every answer comes with receipts:

1. **Citations & raw chunks.** Answers cite numbered sources (`[1]`, `[2]`) and return the exact retrieved text chunks with similarity scores.
2. **Two-layer honest refusal.** Weak retrieval stops before the LLM (saving tokens and latency), and the prompt refuses when retrieved chunks don't contain the answer.
3. **Built to be measured.** Every query is logged to `logs/runs.jsonl` with its immutable `RagConfig`, retrieved files/scores, latency, and token usage.

Built from scratch in Python — **no LangChain or LlamaIndex** — so the entire retrieve, prompt, and generate loop stays transparent and easy to evaluate.

---

## Architecture

```text
INGEST (run once)
docs/*.md  ->  chunker  ->  embedder (all-MiniLM-L6-v2)  ->  Chroma

ASK (every request)
question -> embedder -> Chroma top-k -> confidence check (min_score)
   if weak: return "I don't know based on the docs." + retrieved chunks (0 LLM tokens)
   if ok:   build numbered prompt -> Gemini -> answer with [1][2] citations
then write a JSONL log line and return answer + sources
```

---

## Project Structure

```text
rag-receipts/
  data/docs/            # FastAPI English markdown docs
  src/
    config.py           # Immutable RagConfig dataclass + collection naming
    chunking.py         # Overlapping fixed-size chunker with heading metadata
    ingest.py           # Embed chunks and upsert into local Chroma (cosine space)
    retrieve.py         # Cached embedder + cosine similarity retrieval
    generate.py         # Versioned prompt templates + Google Gemini API call
    logger.py           # Structured JSONL run logger
    app.py              # FastAPI POST /ask endpoint with two-layer refusal
    experiments.py      # "Break it on purpose" experiment runner
  logs/runs.jsonl       # Query history (gitignored)
  README.md
```

---

## How to Run

Create a `.env` file with your Google AI Studio API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Then install, ingest, and serve:

```powershell
pip install fastapi uvicorn chromadb sentence-transformers python-dotenv google-genai
python -m src.ingest
uvicorn src.app:app --reload
```

Open **`http://127.0.0.1:8000/docs`** to try `POST /ask`.

---

## Design Decisions

| Decision | Why it matters |
| --- | --- |
| All settings live in a frozen `RagConfig` | Prevents accidental mutation and makes every experiment reproducible |
| Prompts live in a versioned dict (`PROMPTS`) | Prompt edits can be compared and tracked cleanly |
| Collection name encodes chunk/model config | Separate indexes never mix when testing different chunk sizes |
| `retrieve()` and `generate()` are separate | Makes it easy to tell retrieval failures apart from generation failures |
| Every request appends to `logs/runs.jsonl` | Ready-made input for evaluation in Project 2 and release gating in Project 3 |

---

## Example Q&As (from `logs/runs.jsonl`)

### 1. Answered with citations
- **Question:** `How do I declare a path parameter?`
- **Refused:** `false` | **Tokens:** `in=682, out=62` | **Latency:** `3923ms` (warm cache; `16852ms` cold start)
- **Top retrieved chunk:** `tutorial/path-params.md` (`score: 0.5739`)
- **Answer:**
  > Based on the provided documentation, you can declare a path parameter containing a path using a URL like `/files/{file_path:path}`, where `:path` tells it to match any path [1]. Additionally, a path parameter is always required because it has to be part of the URL path [2].

### 2. Layer 1 refusal (off-topic — skipped Gemini)
- **Question:** `Who won the 2018 World Cup?`
- **Refused:** `true` | **Tokens:** `in=0, out=0` | **Latency:** `113ms`
- **Top retrieved chunk:** `fastapi-people.md` (`score: 0.2895 < 0.35`)
- **Answer:** `I don't know based on the docs.`

### 3. Layer 2 refusal (on-topic, missing from retrieved chunks)
- **Question:** `What is the latest version of FastAPI released today?`
- **Refused:** `true` | **Tokens:** `in=825, out=10` | **Latency:** `3724ms`
- **Top retrieved chunk:** `release-notes.md` (`score: 0.6842`)
- **Answer:** `I don't know based on the docs.`

---

## "Break It On Purpose" Lab

Each broken config was run against the same **10 questions** (5 answerable FastAPI questions, 5 unanswerable) using `python -m src.experiments <name>`.

| Experiment | Change | Answerable (5) | Unanswerable (5) | What happened |
| --- | --- | --- | --- | --- |
| `strict_threshold` | `min_score=0.8` | 0 answered (4 L1, 1 L2 refused) | 5 refused (all L1) | Too strict — blocked 4 valid FastAPI questions before the LLM |
| `loose_threshold` | `min_score=0.0` | 3 answered (2 L2 refused) | 5 refused (all L2) | Wasted **3,047 input tokens** calling Gemini on 4 off-topic questions |
| `top_k_1` | `top_k=1` | 3 answered (2 L2 refused) | 5 refused (4 L1, 1 L2) | Cheap (`~215` in tokens), but lost context for query validation |
| `top_k_15` | `top_k=15` | **5 answered** | 5 refused (4 L1, 1 L2) | Best recall on this set (fixed JSON response & Pydantic), at **~3.7x** token cost (`2,426–3,013` in tokens) |
| `no_overlap` | `chunk_overlap=0` | **5 answered** | 5 refused (4 L1, 1 L2) | `3,144` chunks; shifted boundaries happened to land better hits on this small set |
| `huge_chunks` | `chunk_size=3000, overlap=200` | 4 answered (1 L2 refused) | 5 refused (4 L1, 1 L2) | `629` chunks; diluted similarity scores (`0.48–0.52`) and spiked prompts up to **4,874 tokens** |
| `tiny_chunks` | `chunk_size=50, overlap=10` | 3 answered (2 L2 refused) | 5 refused (2 leaked past L1) | `38,317` chunks; inflated scores let World Cup (`0.390`) & Everest (`0.362`) leak past `0.35`, and answers became fragments |
| `weak_prompt` | Removed *"ONLY context"* rule | 5 answered (no forced citations) | 4 refused (L1), 1 *answered* | Answered previously refused questions and broke exact refusal detection on *"latest version"* (`refused=false` even though the context lacked it) |

---

## What I Learned

- **Receipts separate retrieval failures from generation failures:** When *"latest version of FastAPI"* and *"Pydantic models"* refused, inspecting the raw chunks showed Gemini was right to refuse — retrieval had missed the relevant chunks (e.g., an 8,000-line `release-notes.md` drowned out the top `0.168.0` entry).
- **Similarity thresholds are only a rough signal:** With `50`-character chunks, off-topic questions jumped to `0.390` and `0.362`, slipping past `min_score=0.35` into Gemini.
- **Chunk size trades precision for context and cost:** `3,000`-char chunks diluted embeddings and drove prompts up to `4,874` tokens, while `50`-char chunks ballooned the index to `38,317` fragments.
- **Caching & Layer 1 gating save real time and tokens:** Caching `all-MiniLM-L6-v2` in memory cut warm latency from `16.8s` to `3.9s`, and Layer 1 refusal returned in `113ms` with `0` LLM tokens.
- **Small test sets are noisy:** `no_overlap` scored 5/5 while the baseline missed two questions — proving you need a larger golden dataset and repeatable metrics before trusting a config change.

---

## What's Next

- **Project 2** adds a golden question set (30–50 questions with known answers), retrieval hit rate, and automated faithfulness evaluation on top of `logs/runs.jsonl` and `RagConfig`.
- **Project 3** treats each `RagConfig` as a versioned release with automated pass/fail regression checks.
