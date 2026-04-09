# MedRelate AI — System Architecture

---

## High-Level Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           MedRelate AI Pipeline                              │
│                                                                              │
│  [Step 1] ✅     [Step 2] ✅        [Step 3] ✅       [Step 4] ✅           │
│  openFDA API ──► LLM Extraction ──► Neo4j Graph ──► Vector Indexing         │
│  (fetch_fda)     (process_and_       (build_         (vector_indexing.py)    │
│                   extract.py)         graph.py)       SemanticChunker        │
│                                                       text-embedding-3-small │
│                                                       drug_content_index     │
│                                                                              │
│                                          [Step 5] 🔲 Next                   │
│                                          FastAPI + Graph RAG Backend         │
│                                          ↕                                  │
│                                          [Step 6] 🔲 Planned                │
│                                          React / Next.js Chat UI             │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Data Flow

### Step 1 — Raw Data Ingestion (`fetch_fda_data.py`) ✅

```
diseases.txt  (20 disease names)
    │
    ▼
openFDA Drug Label API
https://api.fda.gov/drug/label.json?search=indications_and_usage:"<disease>"&limit=N
    │  rate-limited (SLEEP_BETWEEN_REQUESTS), error-tolerant
    ▼
drug_raw_data.csv
  Fields: drug_id, brand_name, generic_name, drug_class, route,
          target_disease, raw_indications, raw_adverse_reactions,
          raw_interactions, raw_contraindications, raw_ingredients
```

### Step 2 — LLM Extraction & Cleaning (`process_and_extract.py`) ✅

```
drug_raw_data.csv
    │  pandas: drop rows where brand_name OR generic_name is blank/unknown
    ▼
OpenAI gpt-4o-mini  OR  Google Gemini (via OpenAI-compat endpoint)
    │  JSON-mode prompt → per record:
    │    clean_indications      (string, 2–4 sentences)
    │    clean_contraindications (string, 2–4 sentences)
    │    side_effects           (list[str], ≤15 items)
    │    interacting_drugs      (list[str], ≤15 items)
    │  checkpoint after every LLM_BATCH_SIZE records
    ▼
drug_processed_data.json
```

### Step 3 — Knowledge Graph Construction (`build_graph.py`) ✅

```
drug_processed_data.json
    │  neo4j Python driver (Bolt)
    ▼
Cypher MERGE statements
    │  creates constraints + indexes on first run
    │  fully idempotent — safe to re-run
    ▼
Neo4j Knowledge Graph  →  bolt://neo4j:7687  (Docker)
                           bolt://localhost:7687  (local)
                           Browser UI: http://localhost:7474
```

### Step 4 — Semantic Chunking & Vector Indexing (`vector_indexing.py`) ✅

```
Neo4j Drug nodes  (indications, adverse_reactions, interactions, contraindications)
    │  fetched via Bolt
    ▼
LangChain SemanticChunker
    │  breakpoint_threshold_type = "percentile"  (90th percentile)
    │  internally calls text-embedding-3-small to detect semantic breaks
    │  produces variable-length, semantically coherent chunks
    ▼
OpenAI text-embedding-3-small  (1536-dim vectors)
    │  batched in groups of EMBED_BATCH_SIZE (default 100)
    ▼
Neo4j  — MERGE  (:Chunk {embedding, text, section_type, chunk_seq, …})
                         -[:PART_OF]->(:Drug)
    │  checkpoint: skips already-indexed drugs (pass --force to override)
    ▼
Vector Index  →  drug_content_index
                 dimensions: 1536  |  similarity: cosine
```

**Chunk metadata properties:**

| Property | Type | Description |
|---|---|---|
| `chunk_id` | `string` | Stable SHA-256-based ID — `{drug_id}::{section}::{seq}` |
| `text` | `string` | Raw chunk text |
| `embedding` | `float[]` | 1536-dimensional cosine vector |
| `source_drug_id` | `string` | Parent Drug `id` |
| `source_brand_name` | `string` | Parent Drug brand name |
| `section_type` | `string` | `indications` / `adverse_reactions` / `interactions` / `contraindications` |
| `chunk_seq` | `int` | Position within the original section text |

---

## Graph Schema

### Node Labels

| Label | Unique Key | Other Properties | Notes |
|---|---|---|---|
| `Drug` | `id` | `brand_name`, `generic_name`, `drug_class`, `route`, `indications`, `contraindications`, `adverse_reactions`, `interactions` | `is_reference=true` for drugs only mentioned in interactions |
| `Ingredient` | `name` | — | Normalised to lowercase |
| `Disease` | `name` | — | Normalised to lowercase |
| `SideEffect` | `name` | — | Normalised to lowercase |

### Relationships

| Type | Direction | Source | Semantics |
|---|---|---|---|
| `CONTAINS` | `Drug → Ingredient` | `generic_name` field | Drug contains this active ingredient |
| `TREATS` | `Drug → Disease` | `target_disease` field | Drug is indicated for this condition |
| `HAS_SIDE_EFFECT` | `Drug → SideEffect` | LLM `side_effects[]` | Known / reported adverse effect |
| `INTERACTS_WITH` | `Drug → Drug` | LLM `interacting_drugs[]` | Clinically significant drug-drug interaction |

### Visual Diagram

```
(:Ingredient)<──[:CONTAINS]──(:Drug)──[:TREATS]──►(:Disease)
                                 │
                     ┌───────────┴───────────┐
                     ▼                       ▼
             [:HAS_SIDE_EFFECT]      [:INTERACTS_WITH]
                     │                       │
              (:SideEffect)            (:Drug)
                                 │
                                 │ ◄──[:PART_OF]──(:Chunk {embedding})
                                 │               vector index: drug_content_index
```

---

## Accessing Neo4j

### Connection Details

| Item | Docker (inside container) | Local (host machine) |
|---|---|---|
| Bolt URI | `bolt://neo4j:7687` | `bolt://localhost:7687` |
| Browser URL | — | http://localhost:7474 |
| Username | `neo4j` | `neo4j` |
| Password | value of `NEO4J_PASSWORD` in `.env` | same |

> Default password set in `.env`: **`medrelate_password`**

### Starting Neo4j

```bash
# Start (stays running in the background)
docker compose up -d neo4j

# Check health
docker compose ps

# View logs
docker compose logs neo4j
```

### Sample Cypher Queries

```cypher
-- All node counts by label
MATCH (n)
RETURN labels(n)[0] AS label, count(n) AS total
ORDER BY total DESC

-- All relationship counts by type
MATCH ()-[r]->()
RETURN type(r) AS type, count(r) AS total
ORDER BY total DESC

-- Drugs that treat hypertension
MATCH (d:Drug)-[:TREATS]->(dis:Disease {name: "hypertension"})
RETURN d.brand_name, d.generic_name, d.drug_class
ORDER BY d.brand_name

-- Side effects of a specific drug
MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
WHERE toLower(d.brand_name) CONTAINS "amlodipine"
RETURN d.brand_name, collect(s.name) AS side_effects

-- Drug-drug interactions
MATCH (d:Drug)-[:INTERACTS_WITH]->(d2:Drug)
WHERE d.is_reference IS NULL
RETURN d.brand_name AS drug, d2.brand_name AS interacts_with
LIMIT 30

-- Drugs sharing a side effect
MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect {name: "dizziness"})
RETURN collect(d.brand_name) AS drugs_causing_dizziness

-- Full drug profile
MATCH (d:Drug {brand_name: "Amlodipine Besylate"})
OPTIONAL MATCH (d)-[:CONTAINS]->(i:Ingredient)
OPTIONAL MATCH (d)-[:TREATS]->(dis:Disease)
OPTIONAL MATCH (d)-[:HAS_SIDE_EFFECT]->(s:SideEffect)
OPTIONAL MATCH (d)-[:INTERACTS_WITH]->(d2:Drug)
RETURN d.brand_name,
       collect(DISTINCT i.name)        AS ingredients,
       collect(DISTINCT dis.name)      AS treats,
       collect(DISTINCT s.name)        AS side_effects,
       collect(DISTINCT d2.brand_name) AS interacts_with
```

---

## Infrastructure

### Docker Services

| Service | Image | Ports | Role |
|---|---|---|---|
| `neo4j` | `neo4j:latest` | 7474 (Browser), 7687 (Bolt) | Graph DB — heap 2 G, pagecache 1 G |
| `data-pipeline` | Python 3.12 | — | Step 1: openFDA fetcher |
| `process-extract` | Python 3.12 | — | Step 2: LLM extraction |
| `build-graph` | Python 3.12 | — | Step 3: Graph builder |
| `vector-indexing` | Python 3.12 | — | Step 4: Semantic chunking + vector index |

### Named Volumes

| Volume | Purpose |
|---|---|
| `neo4j_data` | Persistent graph data — survives container restarts |
| `neo4j_logs` | Neo4j server logs |

### Environment Variables

| Variable | Used By | Description |
|---|---|---|
| `FDA_BASE_URL` | Step 1 | openFDA API endpoint |
| `FDA_API_KEY` | Step 1 | Optional — raises rate limit |
| `FDA_LIMIT` | Step 1 | Results per disease query |
| `SLEEP_BETWEEN_REQUESTS` | Step 1 | Anti-rate-limit delay (seconds) |
| `LLM_PROVIDER` | Step 2 | `openai` or `gemini` |
| `LLM_API_KEY` | Step 2 | OpenAI / Gemini key |
| `LLM_MODEL` | Step 2 | Model name (e.g. `gpt-4o-mini`) |
| `LLM_BATCH_SIZE` | Step 2 | Checkpoint save frequency |
| `LLM_BATCH_SLEEP` | Step 2 | Delay between LLM calls (seconds) |
| `NEO4J_URI` | Step 3–4 | Bolt URI — `bolt://neo4j:7687` in Docker, `bolt://localhost:7687` locally |
| `NEO4J_USER` | Step 3–4 | Database username |
| `NEO4J_PASSWORD` | Step 3–4 | Database password |
| `NEO4J_DATABASE` | Step 3–4 | Target database (default: `neo4j`) |
| `OPENAI_API_KEY` | Step 4 | Key for LangChain embeddings (falls back to `LLM_API_KEY`) |
| `EMBEDDING_MODEL` | Step 4 | OpenAI embedding model (default: `text-embedding-3-small`) |
| `EMBED_BATCH_SIZE` | Step 4 | Texts per embedding API call (default: `100`) |

---

## Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 |
| HTTP Client | `requests` | 2.32 |
| Data Processing | `pandas` | 2.2 |
| LLM Client | `openai` SDK | 1.75 (supports Gemini via compat endpoint) |
| Embeddings | `langchain-openai` + `text-embedding-3-small` | ≥0.3 |
| Semantic Chunking | `langchain-experimental` `SemanticChunker` | ≥0.3 |
| Graph Database | Neo4j | latest |
| Neo4j Driver | `neo4j` | 5.28 |
| Config | `python-dotenv` | 1.0 |
| Containerisation | Docker / Docker Compose | — |

---

## Planned Components

### Step 5 — Graph RAG Backend
- **Framework:** FastAPI
- **Retrieval:** Natural-language → Cypher generation → Neo4j sub-graph extraction
- **Generation:** LLM with retrieved graph context as grounding (LangChain / LlamaIndex)
- **API:** Streaming REST endpoints with source citations

### Step 6 — Frontend
- **Framework:** React / Next.js
- **Interface:** Chat UI with graph visualisation and source citations
- **Streaming:** Server-Sent Events or WebSocket for token streaming
