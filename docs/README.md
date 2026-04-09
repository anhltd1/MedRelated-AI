# MedRelate AI

> A medical AI system for drug and disease Q&A, powered by **Graph RAG** (Retrieval-Augmented Generation over a Knowledge Graph).

---

## Overview

MedRelate AI allows clinicians, pharmacists, and patients to ask natural-language questions about drugs and diseases and receive accurate, source-grounded answers. The system builds a rich medical knowledge graph from publicly available drug label data (openFDA), then uses a **Two-Stage Graph RAG pipeline** (vector search → re-ranking → graph expansion) to retrieve highly relevant context and generate responses with a Large Language Model.

---

## Current Status

| Step | Module | Status |
|---|---|---|
| 1 | Raw Data Fetcher (`fetch_fda_data.py`) | ✅ Complete |
| 2 | LLM Extraction & Cleaning (`process_and_extract.py`) | ✅ Complete |
| 3 | Knowledge Graph Builder (`build_graph.py`) | ✅ Complete |
| 4 | Semantic Chunking & Vector Indexing (`vector_indexing.py`) | ✅ Complete |
| 5 | Graph RAG Backend (`backend/`) | ✅ Complete |
| 6 | Frontend (`frontend/`) | ✅ Complete |
| 7 | Two-Stage Retrieval + Re-ranking (`backend/app/rag_service.py`) | ✅ Complete |
| 8 | RAGAS Evaluation (`backend/evaluator.py`) | ✅ Complete |

---

## Architecture

```
Raw Data (openFDA API)
        │
        ▼
[ Step 1 ] ✅  fetch_fda_data.py
  Queries openFDA for 20 diseases → drug_raw_data.csv
        │
        ▼
[ Step 2 ] ✅  process_and_extract.py
  LLM (OpenAI / Gemini) cleans text and extracts
  side_effects[], interacting_drugs[] → drug_processed_data.json
        │
        ▼
[ Step 3 ] ✅  build_graph.py
  Loads JSON → Neo4j Knowledge Graph via Cypher MERGE
        │
        ▼
[ Step 4 ] ✅  vector_indexing.py
  SemanticChunker splits Drug text fields
  text-embedding-3-small embeds each chunk
  (:Chunk {embedding})-[:PART_OF]->(:Drug) in Neo4j
  Native cosine vector index: drug_content_index
        │
        ▼
[ Step 5 ] ✅  backend/app/  (FastAPI)
  Two-Stage Retrieval (rag_service.py):
    Stage 1 — Vector Search   → top VECTOR_TOP_K candidates
    Stage 2 — Re-ranking      → top RERANK_TOP_K chunks (Cohere or CrossEncoder)
    Stage 3 — Graph Expansion → Drug/Disease/SideEffect/Ingredient context
  POST /api/chat  → SSE streaming response
        │
        ▼
[ Step 6 ] ✅  frontend/src/  (Next.js + Tailwind)
  Chat UI with Markdown + Sources panel
        │
        ▼
[ Step 7 ] ✅  backend/evaluator.py  (RAGAS)
  TestsetGenerator → evaluation_testset.csv
  RAGAS evaluate() → evaluation_report.csv
  Metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall
```

---

## Project Structure

```
MedRelate AI/
├── preprocess/
│   ├── data/
│   │   ├── diseases.txt               # Input: 20 diseases to query
│   │   ├── drug_raw_data.csv          # Step 1 output (generated)
│   │   └── drug_processed_data.json   # Step 2 output (generated)
│   ├── fetch_fda_data.py              # Step 1 — openFDA fetcher
│   ├── process_and_extract.py         # Step 2 — LLM extraction
│   ├── build_graph.py                 # Step 3 — Neo4j graph builder
│   └── vector_indexing.py             # Step 4 — Semantic chunking & vector index
├── backend/                           # Step 5 — FastAPI Graph RAG API
│   ├── app/
│   │   ├── main.py                    # FastAPI app + lifespan (Neo4j + embeddings)
│   │   ├── config.py                  # Pydantic settings (reads .env)
│   │   ├── rag_service.py             # Two-Stage Retrieval pipeline  ← Step 7
│   │   ├── retrieval.py               # Legacy single-shot retrieval (used by evaluator)
│   │   └── chat.py                    # POST /api/chat — SSE streaming endpoint
│   ├── evaluator.py                   # RAGAS evaluation script  ← Step 8
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                          # Step 6 — Next.js chat UI
│   ├── src/
│   │   ├── app/                       # Next.js App Router pages
│   │   ├── components/                # ChatMessage, SourcesPanel, ThinkingDots
│   │   └── lib/                       # types.ts, api.ts (SSE client)
│   ├── Dockerfile
│   └── package.json
├── docs/
│   ├── README.md                      # This file
│   ├── architecture.md                # Graph schema + data flow
│   └── requirements.md                # FR / NFR / roadmap
├── .env                               # Local secrets (not committed)
├── .env.example                       # Template for environment variables
├── .gitignore
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

---

## Quick Start

### Prerequisites
- Docker Desktop installed and running
- An OpenAI **or** Google Gemini API key (for Step 2)

### Step 1 — Fetch raw drug data from openFDA

```bash
# Copy and configure environment variables
cp .env.example .env

# Run the fetcher (writes preprocess/data/drug_raw_data.csv)
docker compose run --rm data-pipeline
```

### Step 2 — Extract structured data with LLM

Set your LLM key in `.env`:
```ini
LLM_PROVIDER=openai          # or: gemini
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini        # or: gemini-2.0-flash
```

```bash
# Run extraction (writes preprocess/data/drug_processed_data.json)
docker compose run --rm process-extract
```

> The script is checkpoint-enabled — if interrupted, re-running skips already-processed records.

### Step 3 — Build the Knowledge Graph

```bash
# Start Neo4j (stays running in the background)
docker compose up -d neo4j

# Wait ~20 seconds for Neo4j to be healthy, then run:
docker compose run --rm build-graph
```

### Step 4 — Semantic Chunking & Vector Indexing

Ensure `OPENAI_API_KEY` is set in `.env` (or reuse `LLM_API_KEY` — the script falls back automatically):

```bash
docker compose run --rm vector-indexing
```

This will:
1. Chunk each Drug's text fields using `SemanticChunker`
2. Embed every chunk with `text-embedding-3-small`
3. Write `(:Chunk {embedding})-[:PART_OF]->(:Drug)` nodes into Neo4j
4. Create the `drug_content_index` cosine vector index
5. Run 3 smoke-test searches and print the top-5 results

To force re-indexing of already-processed drugs:
```bash
docker compose run --rm vector-indexing python preprocess/vector_indexing.py --force
```

### Step 5 — Start the Backend + Frontend

Make sure `.env` has `OPENAI_API_KEY` set (or `LLM_API_KEY` as fallback):

```bash
# Start the API server + chat UI
docker compose up -d backend frontend

# Verify the backend is ready
curl http://localhost:8000/health

# Open the chat UI  (Windows)
start http://localhost:3000
```

| Service | URL | Description |
|---|---|---|
| FastAPI Backend | http://localhost:8000 | REST + SSE API |
| FastAPI Docs | http://localhost:8000/docs | Swagger UI |
| Next.js Frontend | http://localhost:3000 | Chat UI |
| Neo4j Browser | http://localhost:7474 | Graph explorer |

> **Full pipeline from scratch:**
> ```bash
> docker compose up -d neo4j
> docker compose run --rm build-graph
> docker compose run --rm vector-indexing
> docker compose up -d backend frontend
> ```

### Running all steps locally (without Docker)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

python preprocess/fetch_fda_data.py
python preprocess/process_and_extract.py
python preprocess/build_graph.py
python preprocess/vector_indexing.py
# Force re-index: python preprocess/vector_indexing.py --force
```

> When running locally, set `NEO4J_URI=bolt://localhost:7687` in `.env`.
> When running inside Docker, use `NEO4J_URI=bolt://neo4j:7687`.

---

## RAGAS Evaluation

The `evaluator.py` script measures retrieval and generation quality using the [RAGAS](https://docs.ragas.io) framework.  
It uses the same Two-Stage Retrieval pipeline as the production backend, so the scores reflect real user experience.

### Metrics

| Metric | What it measures | Target |
|---|---|---|
| **Faithfulness** | Does the answer contain only facts from the retrieved context? | ≥ 0.80 |
| **Answer Relevancy** | Is the answer relevant to the question? | ≥ 0.80 |
| **Context Precision** | Are the retrieved chunks actually useful for the answer? | ≥ 0.70 |
| **Context Recall** | Does the context cover all facts in the ground truth? | ≥ 0.70 |

> ⚠️ If `faithfulness` falls below **0.80**, the script prints a `HIGH RISK OF HALLUCINATION` warning with actionable recommendations.

### Prerequisites

Make sure Neo4j and the backend dependencies are available:

```bash
# Neo4j must be running
docker compose up -d neo4j

# The evaluator runs inside the same Docker image as the backend
docker compose build evaluator
```

### Option A — Evaluate with a pre-saved testset (fastest)

If `docs/evaluation_testset.csv` already exists from a previous run, use it directly:

```bash
docker compose run --rm evaluator --testset /docs/evaluation_testset.csv
```

This skips testset generation and goes straight to:
1. Answering each question with the Two-Stage RAG pipeline
2. Scoring answers with RAGAS
3. Printing a summary table
4. Writing `docs/evaluation_report.csv`

### Option B — Generate a new testset, then evaluate

```bash
docker compose run --rm evaluator --generate-testset
```

This will:
1. Load drug documents from `preprocess/data/drug_processed_data.json`
2. Use RAGAS `TestsetGenerator` with GPT-4o to synthesise diverse test questions
3. Save the testset to `docs/evaluation_testset.csv`
4. Immediately run evaluation on the generated questions

> The testset generator samples 10 documents (≤ 400 words each) to stay within the OpenAI 30k TPM rate limit. Increase `MAX_DOCS` / `MAX_WORDS_PER_DOC` in `evaluator.py` if you have a higher-tier plan.

### Option C — Evaluate ad-hoc questions (quick smoke test)

Pass one or more questions directly on the command line — no CSV needed:

```bash
docker compose run --rm evaluator --questions \
  "What are the side effects of amlodipine?" \
  "Which drugs treat hypertension?" \
  "Are there any contraindications for aspirin?"
```

> Without a `--testset` or `--generate-testset` flag, `evaluator.py` automatically reuses `docs/evaluation_testset.csv` if it exists, or falls back to 5 built-in sample questions.

### Customising the judge LLM

By default the RAGAS judge model is `gpt-4o`. Override it for cost savings:

```bash
docker compose run --rm evaluator \
  --testset /docs/evaluation_testset.csv \
  --eval-model gpt-4o-mini
```

### Reading the output

**Console summary** (printed after evaluation):

```
═══════════════════════════════════════════════════════
         RAGAS EVALUATION SUMMARY
              2025-01-15 14:32
═══════════════════════════════════════════════════════
  faithfulness           ████████████████░░░░  0.8200
  answer_relevancy       ██████████████████░░  0.9100
  context_precision      ██████████████░░░░░░  0.7300
  context_recall         █████████████░░░░░░░  0.6800
═══════════════════════════════════════════════════════
  Report saved → /docs/evaluation_report.csv
```

**CSV report** — `docs/evaluation_report.csv` contains per-question scores:

| question | answer | contexts | ground_truth | faithfulness | answer_relevancy | context_precision | context_recall | retrieved_drugs |
|---|---|---|---|---|---|---|---|---|
| What are the side effects of... | According to data for... | [...] | ... | 0.92 | 0.88 | 0.75 | 0.70 | Amlodipine, Norvasc |

### CLI reference

```
usage: evaluator.py [-h] [--generate-testset | --testset PATH | --questions Q [Q ...]]
                    [--n N] [--eval-model MODEL]

options:
  --generate-testset    Generate a new testset with RAGAS TestsetGenerator, then evaluate
  --testset PATH        Path to an existing testset CSV (must have question/user_input column)
  --questions Q [Q ...] One or more question strings to evaluate directly
  --n N                 Number of questions to generate (default: 20)
  --eval-model MODEL    RAGAS judge LLM (default: gpt-4o)
```

---

## Accessing the Neo4j Knowledge Graph

### Browser UI

| Item | Value |
|---|---|
| URL | http://localhost:7474 |
| Username | `neo4j` |
| Password | *(value of `NEO4J_PASSWORD` in `.env`)* |
| Connect URL | `bolt://localhost:7687` |

Open the browser, enter the credentials above, and you will land in the Neo4j Browser where you can run Cypher queries interactively.

### Useful Cypher Queries

**Browse the full graph (limit 50 nodes):**
```cypher
MATCH (n) RETURN n LIMIT 50
```

**List all Drug nodes:**
```cypher
MATCH (d:Drug)
WHERE d.is_reference IS NULL
RETURN d.brand_name, d.generic_name, d.drug_class, d.route
ORDER BY d.brand_name
LIMIT 30
```

**Which drugs treat a specific disease?**
```cypher
MATCH (d:Drug)-[:TREATS]->(dis:Disease {name: "hypertension"})
RETURN d.brand_name, d.generic_name, d.drug_class
ORDER BY d.brand_name
```

**What are the side effects of a drug?**
```cypher
MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
WHERE toLower(d.brand_name) CONTAINS "amlodipine"
RETURN d.brand_name, collect(s.name) AS side_effects
```

**Find drug-drug interactions:**
```cypher
MATCH (d:Drug)-[:INTERACTS_WITH]->(d2:Drug)
WHERE d.is_reference IS NULL
RETURN d.brand_name AS drug, d2.brand_name AS interacts_with
LIMIT 25
```

**Which drugs share the same side effect?**
```cypher
MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect {name: "dizziness"})
RETURN collect(d.brand_name) AS drugs_causing_dizziness
```

**Full drug profile (all relationships):**
```cypher
MATCH (d:Drug {brand_name: "Amlodipine Besylate"})
OPTIONAL MATCH (d)-[:CONTAINS]->(i:Ingredient)
OPTIONAL MATCH (d)-[:TREATS]->(dis:Disease)
OPTIONAL MATCH (d)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
OPTIONAL MATCH (d)-[:INTERACTS_WITH]->(d2:Drug)
RETURN d, collect(DISTINCT i.name) AS ingredients,
       collect(DISTINCT dis.name) AS diseases,
       collect(DISTINCT s.name)   AS side_effects,
       collect(DISTINCT d2.brand_name) AS interactions
```

**Count nodes by label:**
```cypher
MATCH (n)
RETURN labels(n)[0] AS label, count(n) AS count
ORDER BY count DESC
```

**Count relationships by type:**
```cypher
MATCH ()-[r]->()
RETURN type(r) AS relationship, count(r) AS count
ORDER BY count DESC
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `FDA_BASE_URL` | `https://api.fda.gov/drug/label.json` | openFDA endpoint |
| `FDA_API_KEY` | *(empty)* | Optional API key for higher rate limits |
| `FDA_LIMIT` | `10` | Max drug records returned per disease |
| `SLEEP_BETWEEN_REQUESTS` | `0.5` | Seconds between API calls |
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `LLM_API_KEY` | *(required)* | OpenAI or Gemini API key |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `LLM_BATCH_SIZE` | `5` | Checkpoint save frequency |
| `LLM_BATCH_SLEEP` | `1.0` | Seconds between LLM calls |
| `NEO4J_URI` | `bolt://neo4j:7687` | Bolt URI — use `localhost` when running locally |
| `NEO4J_USER` | `neo4j` | Database username |
| `NEO4J_PASSWORD` | *(required)* | Database password |
| `NEO4J_DATABASE` | `neo4j` | Target database name |
| `OPENAI_API_KEY` | *(falls back to `LLM_API_KEY`)* | Key for LangChain embeddings |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `EMBED_BATCH_SIZE` | `100` | Texts per embedding API call |
| `CHAT_MODEL` | `gpt-4o-mini` | LLM model used by the backend |
| `VECTOR_TOP_K` | `20` | Stage 1: number of candidate chunks from vector search |
| `RERANK_TOP_K` | `5` | Stage 2: chunks kept after re-ranking |
| `COHERE_API_KEY` | *(empty)* | Cohere re-ranker key; leave blank to use local CrossEncoder |

---

## Data Sources

- **openFDA Drug Label API** — <https://open.fda.gov/apis/drug/label/>

---

## Tech Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 |
| HTTP Client | `requests` | 2.32 |
| Data Processing | `pandas` | 2.2 |
| LLM Client | `openai` SDK | 1.75 |
| Embeddings | `langchain-openai` + `text-embedding-3-small` | ≥ 0.3 |
| Semantic Chunking | `langchain-experimental` `SemanticChunker` | ≥ 0.3 |
| Re-ranking (API) | Cohere Rerank v3 via `langchain-cohere` | ≥ 0.3 |
| Re-ranking (local) | `sentence-transformers` CrossEncoder | ≥ 3.0 |
| Graph Database | Neo4j | latest |
| Neo4j Driver | `neo4j` | 5.28 |
| API Framework | FastAPI + Uvicorn | 0.115 / 0.30 |
| Frontend | Next.js + React | 14 / 18 |
| UI Styling | Tailwind CSS | 3.4 |
| Markdown | `react-markdown` + `remark-gfm` | 9 / 4 |
| Config | `python-dotenv` | 1.0 |
| Evaluation | RAGAS | 0.2.6 |
| Evaluation Data | HuggingFace `datasets` | ≥ 2.18 |
| Containerisation | Docker / Docker Compose | — |
