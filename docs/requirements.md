# MedRelate AI — Requirements

---

## 1. Functional Requirements

### FR-01 — Data Ingestion (Step 1 — ✅ Complete)

| ID | Requirement |
|---|---|
| FR-01-1 | The system shall read a list of diseases from `preprocess/data/diseases.txt` |
| FR-01-2 | For each disease, the system shall query the openFDA Drug Label API |
| FR-01-3 | The system shall extract: `drug_id`, `brand_name`, `generic_name`, `drug_class`, `route`, `target_disease`, `raw_indications`, `raw_adverse_reactions`, `raw_interactions`, `raw_contraindications`, `raw_ingredients` |
| FR-01-4 | The system shall deduplicate drug records based on `set_id` |
| FR-01-5 | The system shall output results to `preprocess/data/drug_raw_data.csv` |
| FR-01-6 | The system shall handle API errors gracefully and continue processing remaining diseases |

### FR-02 — LLM Extraction & Cleaning (Step 2 — ✅ Complete)

| ID | Requirement |
|---|---|
| FR-02-1 | The system shall drop rows where `brand_name` or `generic_name` is empty or "unknown" |
| FR-02-2 | The system shall call an LLM (OpenAI or Gemini) to extract structured fields from raw text |
| FR-02-3 | Extracted fields per drug: `clean_indications` (string), `clean_contraindications` (string), `side_effects` (list), `interacting_drugs` (list) |
| FR-02-4 | The system shall support checkpoint-based resumption — already-processed records are skipped on re-run |
| FR-02-5 | The system shall apply a configurable delay between LLM calls to respect rate limits |
| FR-02-6 | The system shall output results to `preprocess/data/drug_processed_data.json` |

### FR-03 — Knowledge Graph Construction (Step 3 — ✅ Complete)

| ID | Requirement |
|---|---|
| FR-03-1 | The system shall connect to a Neo4j instance using Bolt protocol |
| FR-03-2 | The system shall create uniqueness constraints for all node labels before ingestion |
| FR-03-3 | The system shall create `Drug`, `Ingredient`, `Disease`, and `SideEffect` nodes using `MERGE` (idempotent) |
| FR-03-4 | The system shall create `CONTAINS`, `TREATS`, `HAS_SIDE_EFFECT`, and `INTERACTS_WITH` relationships using `MERGE` |
| FR-03-5 | For drug interactions referencing drugs not in the dataset, the system shall create lightweight reference nodes (`is_reference=true`) |
| FR-03-6 | The graph shall support Cypher queries for drug lookups by name, disease, side effect, or interaction |

### FR-04 — Semantic Chunking & Vector Indexing (Step 4 — ✅ Complete)

| ID | Requirement |
|---|---|
| FR-04-1 | The system shall read Drug nodes from Neo4j and extract text from `indications`, `adverse_reactions`, `interactions`, and `contraindications` fields |
| FR-04-2 | The system shall split each text field using `SemanticChunker` (LangChain) with a 90th-percentile breakpoint threshold |
| FR-04-3 | Each resulting chunk shall carry metadata: `source_drug_id`, `source_brand_name`, `section_type`, `chunk_seq` |
| FR-04-4 | The system shall embed all chunks using OpenAI `text-embedding-3-small` (1536 dimensions) in configurable batches |
| FR-04-5 | The system shall write `(:Chunk {embedding, …})-[:PART_OF]->(:Drug)` nodes into Neo4j using `MERGE` (idempotent) |
| FR-04-6 | The system shall create a native Neo4j cosine vector index named `drug_content_index` on `Chunk.embedding` |
| FR-04-7 | The system shall skip already-indexed drugs by default; re-indexing can be forced with `--force` |
| FR-04-8 | The system shall expose a `test_vector_search(query)` function for smoke-testing the vector index |

### FR-05 — Graph RAG Backend (Step 5 — 🔲 Next)

| ID | Requirement |
|---|---|
| FR-04-1 | The system shall expose a REST API for natural-language Q&A |
| FR-04-2 | The backend shall translate user queries into Cypher and retrieve relevant sub-graphs from Neo4j |
| FR-04-3 | The backend shall pass retrieved graph context to an LLM and return a grounded, cited answer |
| FR-04-4 | The API shall support streaming responses |

### FR-06 — Frontend (Step 6 — 🔲 Planned)

| ID | Requirement |
|---|---|
| FR-05-1 | The system shall provide a web-based chat interface |
| FR-05-2 | Answers shall include source citations from the knowledge graph |
| FR-05-3 | The UI shall display relevant graph visualisations alongside answers |

---

## 2. Non-Functional Requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-01 | Reliability | API fetch errors must not crash the pipeline; all errors are logged and skipped |
| NFR-02 | Performance | Rate limiting between API calls (`SLEEP_BETWEEN_REQUESTS`) prevents IP blocks |
| NFR-03 | Security | All API keys and secrets must be stored in `.env` and never committed to Git |
| NFR-04 | Portability | The entire system must run inside Docker containers with no host-side setup beyond Docker |
| NFR-05 | Maintainability | Each pipeline step is an independent, self-contained module |
| NFR-06 | Scalability | The disease list and API limit are configurable via environment variables |
| NFR-07 | Data Quality | Deduplication is enforced at pipeline level using `set_id` (Step 1) and `MERGE` Cypher (Step 3) |
| NFR-08 | Resumability | LLM extraction (Step 2) and vector indexing (Step 4) use checkpointing — safe to interrupt and resume |
| NFR-09 | Graph Integrity | All Cypher writes use `MERGE` — every pipeline script is fully idempotent |
| NFR-10 | Vector Search | Vector index must support cosine similarity queries returning the top-k most relevant chunks |

---

## 3. Data Schemas

### 3.1 `drug_raw_data.csv` (Step 1 output)

| Column | Source Field | Description |
|---|---|---|
| `drug_id` | `set_id` | Unique label identifier; used for deduplication |
| `brand_name` | `openfda.brand_name[0]` | Commercial brand name |
| `generic_name` | `openfda.generic_name[0]` | INN / generic name |
| `drug_class` | `openfda.pharm_class_epc` (joined `\|`) | Pharmacological class |
| `route` | `openfda.route` (joined `\|`) | Administration route(s) |
| `target_disease` | *(query input)* | Disease used as the search term |
| `raw_indications` | `indications_and_usage[0]` | Full indications text |
| `raw_adverse_reactions` | `adverse_reactions[0]` | Full adverse reactions text |
| `raw_interactions` | `drug_interactions[0]` | Full drug interactions text |
| `raw_contraindications` | `contraindications[0]` | Full contraindications text |
| `raw_ingredients` | `active_ingredient[0]` | Active ingredient(s) text |

### 3.2 `drug_processed_data.json` (Step 2 output)

Extends the CSV columns above with the following LLM-extracted fields:

| Column | Type | Description |
|---|---|---|
| `clean_indications` | `string` | LLM-summarised indications (2–4 sentences) |
| `clean_contraindications` | `string` | LLM-summarised contraindications (2–4 sentences) |
| `side_effects` | `list[str]` | Extracted symptom names (max 15) |
| `interacting_drugs` | `list[str]` | Extracted interacting drug names (max 15) |

### 3.3 Neo4j Graph Schema (Step 3 output)

**Nodes:**

| Label | Unique Key | Other Properties |
|---|---|---|
| `Drug` | `id` | `brand_name`, `generic_name`, `drug_class`, `route`, `indications`, `contraindications`, `adverse_reactions`, `interactions`, `is_reference`? |
| `Ingredient` | `name` | — |
| `Disease` | `name` | — |
| `SideEffect` | `name` | — |

**Relationships:**

| Type | From → To | Source |
|---|---|---|
| `CONTAINS` | `Drug → Ingredient` | `generic_name` field |
| `TREATS` | `Drug → Disease` | `target_disease` field |
| `HAS_SIDE_EFFECT` | `Drug → SideEffect` | LLM `side_effects[]` |
| `INTERACTS_WITH` | `Drug → Drug` | LLM `interacting_drugs[]` |

---

## 4. Development Roadmap

| Step | Module | Status | Output |
|---|---|---|---|
| 1 | Data Pipeline (`fetch_fda_data.py`) | ✅ Complete | `drug_raw_data.csv` |
| 2 | LLM Extraction (`process_and_extract.py`) | ✅ Complete | `drug_processed_data.json` |
| 3 | Graph Builder (`build_graph.py`) | ✅ Complete | Neo4j Knowledge Graph |
| 4 | Vector Indexing (`vector_indexing.py`) | ✅ Complete | `Chunk` nodes + `drug_content_index` |
| 5 | Graph RAG Backend (FastAPI) | 🔲 Next | REST API |
| 6 | Frontend (React / Next.js) | 🔲 Planned | Chat UI |
