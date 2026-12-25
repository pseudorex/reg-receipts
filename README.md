# Docs Q&A With Receipts + Eval Harness

A RAG API over the **FastAPI documentation** built from scratch in Python (**no LangChain or LlamaIndex**), paired with an automated **35-question evaluation harness**. Every answer comes with receipts: numbered citations (`[1]`, `[2]`), raw retrieved chunks, cosine similarity scores, immutable `RagConfig`, and a structured JSONL run log. When the docs don't support an answer, it refuses honestly via a two-layer refusal design instead of hallucinating.

---

## Evaluation Results (35-Question Golden Set)

Measured with `python -m src.eval_run <config>` and `python -m src.compare_eval` across **25 answerable** + **10 unanswerable** questions (`5` off-topic + `5` tricky on-topic):

| Config | Hit@k | MRR | RefusalAcc | CiteRate | Faithful | AvgTok | AvgMs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`baseline`** (`top_k=4`, `prompt=v1`) | 100.0% | 0.8400 | 94.3% | **91.3%** | **100.0%** | **565** | **4895** |
| **`top_k_15`** (`top_k=15`, `prompt=v1`) | 100.0% | 0.8400 | **100.0%** | 88.0% | **100.0%** | 2112 | 5457 |
| **`weak_prompt`** (`top_k=4`, `prompt=v_weak`) | 100.0% | 0.8400 | 88.6% | 13.8% | 79.3% | 535 | 5487 |

**Key findings:**
- **`baseline` vs `top_k_15`:** Raising `top_k` from `4` to `15` fixed both missed answerable questions (`q03` Pydantic request body & `q24` async tests), hitting **100.0% Refusal Accuracy** (25/25 answered, 10/10 refused) — at **3.7×** more input tokens (`565` → `2,112`).
- **`baseline` vs `weak_prompt`:** With identical retrieval (`Hit@4 = 100%`, `MRR = 0.8400`), removing the strict *"Use ONLY the numbered context"* rule dropped **Citation Rate** from `91.3%` → **`13.8%`**, **Faithfulness** from `100.0%` → **`79.3%`**, and missed **all 4** tricky on-topic refusals (`q31`, `q32`, `q33`, `q35`).
- **Layer 1 + Layer 2 refusal:** Layer 1 (`min_score=0.35`) blocked 6/10 unanswerable questions before calling Gemini (`0` tokens, `~113ms`); Layer 2 caught the remaining 4 tricky FastAPI-sounding questions inside the prompt.

---

## Architecture

```text
INGEST (run once)
docs/*.md  ->  chunker  ->  embedder (all-MiniLM-L6-v2)  ->  Chroma (cosine space)

ASK (every request)
question -> embedder -> Chroma top-k -> confidence check (min_score)
   if weak: return "I don't know based on the docs." + retrieved chunks (0 LLM tokens)
   if ok:   build numbered prompt -> Gemini -> answer with [1][2] citations
then write a JSONL log line and return answer + sources

EVAL (offline benchmark)
eval/golden_set.jsonl -> retrieve (Hit@k, MRR) -> generate (RefusalAcc, CiteRate) -> Gemini judge (Faithfulness)
                      -> eval/reports/<config>.json -> compare_eval
```

---

## Project Structure

```text
rag-receipts/
  data/docs/            # FastAPI English markdown docs
  eval/
    golden_set.jsonl    # 35-question benchmark (25 answerable, 10 unanswerable)
    reports/            # Saved JSON evaluation reports per config
  src/
    config.py           # Immutable RagConfig dataclass + collection naming
    chunking.py         # Overlapping fixed-size chunker with heading metadata
    ingest.py           # Embed chunks and upsert into local Chroma (cosine space)
    retrieve.py         # Cached embedder + cosine similarity retrieval
    generate.py         # Versioned prompt templates + Google Gemini API call
    logger.py           # Structured JSONL run logger
    app.py              # FastAPI POST /ask endpoint with two-layer refusal
    experiments.py      # "Break it on purpose" experiment runner
    eval_retrieval.py   # Retrieval-only eval (Hit Rate@k, MRR, L1 Gate Acc)
    eval_judge.py       # LLM-as-a-judge faithfulness evaluator
    eval_run.py         # Full 35-question eval runner with retry logic
    compare_eval.py     # Side-by-side comparison table across saved reports
  logs/runs.jsonl       # Query history (gitignored)
  requirements.txt      # Pinned Python dependencies
  README.md
```

---

## How to Run

Create a `.env` file with your Google AI Studio API key:

```env
GEMINI_API_KEY=your_api_key_here
```

### 1. Install, Ingest, and Serve
```powershell
pip install -r requirements.txt
python -m src.ingest
uvicorn src.app:app --reload
```
Open **`http://127.0.0.1:8000/docs`** to test `POST /ask`.

### 2. Run the Evaluation Harness
```powershell
python -m src.eval_retrieval            # Fast local check (0 LLM calls)
python -m src.eval_run baseline         # Full 35-Q eval -> eval/reports/baseline.json
python -m src.eval_run top_k_15
python -m src.eval_run weak_prompt
python -m src.compare_eval              # Side-by-side table
```

---

## Design Decisions

| Decision | Why it matters |
| --- | --- |
| All settings live in a frozen `RagConfig` | Prevents accidental mutation and makes every experiment reproducible |
| Prompts live in a versioned dict (`PROMPTS`) | Prompt edits can be compared and tracked cleanly |
| Collection name encodes chunk/model config | Separate indexes never mix when testing different chunk sizes |
| `retrieve()` and `generate()` are separate | Separates retrieval failures from generation failures |
| Every request appends to `logs/runs.jsonl` | Feeds offline evaluation and future release gating |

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

## "Break It On Purpose" Lab (10-Question Exploratory Run)

Before building the full 35-question eval harness, each broken config was run against 10 questions (5 answerable, 5 unanswerable) using `python -m src.experiments <name>`:

| Experiment | Change | Answerable (5) | Unanswerable (5) | What happened |
| --- | --- | --- | --- | --- |
| `strict_threshold` | `min_score=0.8` | 0 answered (4 L1, 1 L2 refused) | 5 refused (all L1) | Too strict — blocked 4 valid FastAPI questions before the LLM |
| `loose_threshold` | `min_score=0.0` | 3 answered (2 L2 refused) | 5 refused (all L2) | Wasted **3,047 input tokens** calling Gemini on 4 off-topic questions |
| `top_k_1` | `top_k=1` | 3 answered (2 L2 refused) | 5 refused (4 L1, 1 L2) | Cheap (`~215` in tokens), but lost context for query validation |
| `top_k_15` | `top_k=15` | **5 answered** | 5 refused (4 L1, 1 L2) | Best recall on this set, at **~3.7×** token cost (`2,426–3,013` in tokens) |
| `no_overlap` | `chunk_overlap=0` | **5 answered** | 5 refused (4 L1, 1 L2) | `3,144` chunks; shifted boundaries happened to land better hits on this small set |
| `huge_chunks` | `chunk_size=3000, overlap=200` | 4 answered (1 L2 refused) | 5 refused (4 L1, 1 L2) | `629` chunks; diluted similarity scores (`0.48–0.52`) and spiked prompts up to **4,874 tokens** |
| `tiny_chunks` | `chunk_size=50, overlap=10` | 3 answered (2 L2 refused) | 5 refused (2 leaked past L1) | `38,317` chunks; inflated scores let World Cup (`0.390`) & Everest (`0.362`) leak past `0.35`, and answers became fragments |
| `weak_prompt` | Removed *"ONLY context"* rule | 5 answered (no forced citations) | 4 refused (L1), 1 *answered* | Answered previously refused questions and broke exact refusal detection on *"latest version"* |

---

## What I Learned

- **Receipts separate retrieval failures from generation failures:** When *"latest version of FastAPI"* refused, raw chunks showed Gemini was right to refuse — retrieval had pulled the middle of an 8,000-line `release-notes.md`. Conversely, `weak_prompt` had identical `Hit@4 = 100%` and `MRR = 0.8400`, proving its drop was a pure generation failure.
- **Similarity thresholds are only a rough signal:** With `50`-character chunks, off-topic questions jumped to `0.390` and `0.362`, slipping past `min_score=0.35` into Gemini.
- **Chunk size trades precision for context and cost:** `3,000`-char chunks diluted embeddings and drove prompts up to `4,874` tokens, while `50`-char chunks ballooned the index to `38,317` fragments.
- **Caching & Layer 1 gating save real time and tokens:** Caching `all-MiniLM-L6-v2` in memory cut warm latency from `16.8s` to `3.9s`, and Layer 1 refusal returned in `113ms` with `0` LLM tokens.

---

## What's Next

- **Project 3 (Release-Gated RAG):** Save each `RagConfig` + eval report as an immutable versioned release (`v1`, `v2`, ...), enforce automated regression gates (blocking drops in faithfulness, citation rate, or refusal accuracy), and support 1-command rollback.
- **Project 4 (RAG Reliability Platform):** Add hybrid search (BM25 + Dense + reranking), background re-embedding, shadow traffic, and automatic rollback.
