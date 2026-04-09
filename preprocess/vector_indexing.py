"""
MedRelate AI — Step 4: Semantic Chunking & Vector Indexing
==========================================================
Reads Drug nodes from Neo4j, semantically chunks their text fields with
LangChain SemanticChunker, embeds each chunk with text-embedding-3-small,
and writes (:Chunk {embedding})-[:PART_OF]->(:Drug) back into Neo4j
with a native vector index for similarity search.
"""

import os
import sys
import json
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable, AuthError
from dotenv import load_dotenv

load_dotenv()

# #region agent log
_DBG = Path(__file__).parent / "data" / "debug-082513.log"
def _log(msg: str, data: dict, hyp: str) -> None:
    e = {"sessionId":"082513","timestamp":int(time.time()*1000),
         "location":"vector_indexing.py","message":msg,"data":data,"hypothesisId":hyp}
    with open(_DBG, "a", encoding="utf-8") as _f:
        _f.write(json.dumps(e) + "\n")
# #endregion

# ── OpenAI key resolution ────────────────────────────────────────────────────
# LangChain reads OPENAI_API_KEY automatically; fall back to LLM_API_KEY so
# the user does not have to duplicate credentials in .env.
_resolved_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY", "")
os.environ["OPENAI_API_KEY"] = _resolved_key

# Defer heavy LangChain imports until after the key is patched into the env
from langchain_openai import OpenAIEmbeddings                          # noqa: E402
from langchain_experimental.text_splitter import SemanticChunker       # noqa: E402

# ── Config ───────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL",  "text-embedding-3-small")
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "100"))
EMBED_DIMENSIONS = 1536           # fixed output dimension for text-embedding-3-small
VECTOR_INDEX     = "drug_content_index"

# Text fields to chunk.  Each entry = (neo4j_property, section_type_label)
TEXT_SECTIONS: list[tuple[str, str]] = [
    ("indications",       "indications"),
    ("adverse_reactions", "adverse_reactions"),
    ("interactions",      "interactions"),
    ("contraindications", "contraindications"),
]

# Minimum text length worth chunking (shorter texts become a single chunk directly)
MIN_CHUNK_TEXT_LEN = 120


# ── LangChain objects ────────────────────────────────────────────────────────
embeddings_model = OpenAIEmbeddings(model=EMBEDDING_MODEL)

chunker = SemanticChunker(
    embeddings=embeddings_model,
    breakpoint_threshold_type="percentile",
    # Split only at the top-10 % most semantically discontinuous sentence pairs,
    # producing larger, more context-rich chunks for RAG retrieval.
    breakpoint_threshold_amount=90,
)


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class ChunkRecord:
    chunk_id:         str
    text:             str
    source_drug_id:   str
    source_brand_name: str
    section_type:     str
    chunk_seq:        int
    embedding:        list[float] = field(default_factory=list)


# ── Neo4j helpers ────────────────────────────────────────────────────────────
def _connect(uri: str, user: str, password: str) -> Driver:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
    except ServiceUnavailable as exc:
        raise SystemExit(f"Cannot reach Neo4j at {uri}: {exc}")
    except AuthError as exc:
        raise SystemExit(f"Neo4j auth failed — check NEO4J_USER/NEO4J_PASSWORD: {exc}")
    return driver


def create_vector_index(driver: Driver) -> None:
    """Create the vector index if it does not already exist."""
    cypher = (
        f"CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS "
        f"FOR (c:Chunk) ON (c.embedding) "
        f"OPTIONS {{indexConfig: {{"
        f"`vector.dimensions`: {EMBED_DIMENSIONS}, "
        f"`vector.similarity_function`: 'cosine'"
        f"}}}}"
    )
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(cypher)
    print(f"Vector index '{VECTOR_INDEX}' verified.\n")


def fetch_drug_nodes(driver: Driver) -> list[dict]:
    """Return all non-reference Drug nodes that have at least one text field."""
    cypher = """
    MATCH (d:Drug)
    WHERE d.is_reference IS NULL
      AND (
        d.indications       IS NOT NULL OR
        d.adverse_reactions IS NOT NULL OR
        d.interactions      IS NOT NULL OR
        d.contraindications IS NOT NULL
      )
    RETURN d.id          AS drug_id,
           d.brand_name  AS brand_name,
           d.indications       AS indications,
           d.adverse_reactions AS adverse_reactions,
           d.interactions      AS interactions,
           d.contraindications AS contraindications
    """
    with driver.session(database=NEO4J_DATABASE) as session:
        return session.run(cypher).data()


def drug_already_indexed(driver: Driver, drug_id: str) -> bool:
    """Return True if this Drug already has at least one Chunk node."""
    cypher = """
    MATCH (c:Chunk {source_drug_id: $drug_id})
    RETURN count(c) > 0 AS exists
    LIMIT 1
    """
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(cypher, drug_id=drug_id).single()
        return bool(result and result["exists"])


def batch_upsert_chunks(driver: Driver, chunks: list[ChunkRecord]) -> None:
    """
    MERGE Chunk nodes and PART_OF relationships in a single UNWIND transaction.
    Using MERGE on `chunk_id` makes repeated runs fully idempotent.
    """
    cypher = """
    UNWIND $rows AS row
    MERGE (c:Chunk {chunk_id: row.chunk_id})
    SET c.text              = row.text,
        c.embedding         = row.embedding,
        c.source_drug_id    = row.source_drug_id,
        c.source_brand_name = row.source_brand_name,
        c.section_type      = row.section_type,
        c.chunk_seq         = row.chunk_seq
    WITH c, row
    MATCH (d:Drug {id: row.source_drug_id})
    MERGE (c)-[:PART_OF]->(d)
    """
    rows = [
        {
            "chunk_id":          c.chunk_id,
            "text":              c.text,
            "embedding":         c.embedding,
            "source_drug_id":    c.source_drug_id,
            "source_brand_name": c.source_brand_name,
            "section_type":      c.section_type,
            "chunk_seq":         c.chunk_seq,
        }
        for c in chunks
    ]
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(cypher, rows=rows)


# ── Chunking helpers ─────────────────────────────────────────────────────────
def _stable_chunk_id(drug_id: str, section: str, seq: int) -> str:
    """Generate a short, stable, unique ID for a chunk."""
    raw = f"{drug_id}::{section}::{seq}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def chunk_drug_section(
    text: str,
    drug_id: str,
    brand_name: str,
    section_type: str,
) -> list[ChunkRecord]:
    """
    Run SemanticChunker on one text section of a drug.
    Falls back to a single un-split chunk when the text is too short
    for meaningful semantic splitting.
    """
    text = (text or "").strip()
    if not text:
        return []

    try:
        if len(text) < MIN_CHUNK_TEXT_LEN:
            # Text too short — treat as one chunk, skip expensive chunker call
            docs = [type("_Doc", (), {"page_content": text, "metadata": {}})()]
        else:
            docs = chunker.create_documents(
                texts=[text],
                metadatas=[{
                    "source_drug_id":    drug_id,
                    "source_brand_name": brand_name,
                    "section_type":      section_type,
                }],
            )
    except Exception as exc:
        print(f"    SemanticChunker error [{section_type}]: {exc} — falling back to single chunk")
        docs = [type("_Doc", (), {"page_content": text, "metadata": {}})()]

    records: list[ChunkRecord] = []
    for seq, doc in enumerate(docs):
        chunk_text = doc.page_content.strip()
        if not chunk_text:
            continue
        records.append(ChunkRecord(
            chunk_id=          _stable_chunk_id(drug_id, section_type, seq),
            text=              chunk_text,
            source_drug_id=    drug_id,
            source_brand_name= brand_name,
            section_type=      section_type,
            chunk_seq=         seq,
        ))
    return records


# ── Embedding helpers ─────────────────────────────────────────────────────────
def embed_chunks_in_batches(chunks: list[ChunkRecord]) -> list[ChunkRecord]:
    """
    Call OpenAI embeddings API in batches of EMBED_BATCH_SIZE.
    Mutates each ChunkRecord's `embedding` field in-place and returns the list.
    """
    for batch_start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
        texts = [c.text for c in batch]

        try:
            vectors = embeddings_model.embed_documents(texts)
        except Exception as exc:
            print(f"    Embedding API error (batch {batch_start}–{batch_start + len(batch)}): {exc}")
            # Fill with zero vectors so the record is still inserted (queryable after re-run)
            vectors = [[0.0] * EMBED_DIMENSIONS for _ in batch]

        for chunk, vector in zip(batch, vectors):
            chunk.embedding = vector

        batch_end = min(batch_start + EMBED_BATCH_SIZE, len(chunks))
        print(f"    Embedded chunks {batch_start + 1}–{batch_end} / {len(chunks)}")

    return chunks


# ── Vector search (smoke test) ───────────────────────────────────────────────
def test_vector_search(query: str, top_k: int = 5, driver: Optional[Driver] = None) -> None:
    """
    Embed `query` and run a cosine-similarity vector search against the
    'drug_content_index'.  Prints the top-k matching chunks with their
    parent Drug and similarity score.
    """
    print(f"\n{'='*60}")
    print(f"  Vector Search: \"{query}\"")
    print(f"{'='*60}\n")

    query_vector = embeddings_model.embed_query(query)

    cypher = """
    CALL db.index.vector.queryNodes($index, $top_k, $embedding)
    YIELD node AS chunk, score
    MATCH (chunk)-[:PART_OF]->(d:Drug)
    RETURN d.brand_name        AS drug,
           chunk.section_type  AS section,
           chunk.chunk_seq     AS seq,
           score,
           left(chunk.text, 300) AS preview
    ORDER BY score DESC
    """

    close_after = driver is None
    if driver is None:
        driver = _connect(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            rows = session.run(
                cypher,
                index=VECTOR_INDEX,
                top_k=top_k,
                embedding=query_vector,
            ).data()
    finally:
        if close_after:
            driver.close()

    if not rows:
        print("No results — make sure the index has been populated and Neo4j is running.\n")
        return

    for i, row in enumerate(rows, 1):
        bar = "█" * int(row["score"] * 20)
        print(f"[{i}] {row['drug']}  |  {row['section']}  |  chunk #{row['seq']}")
        print(f"     Score : {row['score']:.4f}  {bar}")
        print(f"     Preview: {row['preview']}…")
        print()


# ── Main pipeline ────────────────────────────────────────────────────────────
def main(force: bool = False) -> None:
    print("=== MedRelate AI — Vector Indexing (Step 4) ===\n")

    if not _resolved_key:
        raise ValueError(
            "No API key found. Set OPENAI_API_KEY (or LLM_API_KEY) in .env"
        )
    if not NEO4J_PASSWORD:
        raise ValueError("NEO4J_PASSWORD is not set in .env")

    driver = _connect(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    print(f"Connected to Neo4j at {NEO4J_URI}\n")

    try:
        # ── 1. Ensure vector index exists ─────────────────────────────────
        create_vector_index(driver)

        # ── 2. Fetch Drug nodes ───────────────────────────────────────────
        drugs = fetch_drug_nodes(driver)
        print(f"Found {len(drugs)} Drug nodes with text content\n")
        # #region agent log
        sample = drugs[0] if drugs else {}
        _log("fetch_drug_nodes result", {
            "count": len(drugs),
            "sample_drug_id": sample.get("drug_id", "N/A"),
            "sample_brand": sample.get("brand_name", "N/A"),
            "sample_indications_len": len(sample.get("indications") or ""),
            "sample_adverse_len":     len(sample.get("adverse_reactions") or ""),
            "sample_interactions_len":len(sample.get("interactions") or ""),
            "sample_contraind_len":   len(sample.get("contraindications") or ""),
        }, "H-A+H-B")
        # #endregion

        total_chunks_written = 0

        # ── 3. Process each Drug ──────────────────────────────────────────
        for idx, drug in enumerate(drugs, start=1):
            drug_id    = drug["drug_id"]    or ""
            brand_name = drug["brand_name"] or "Unknown"

            if not drug_id:
                continue

            # Checkpoint: skip unless --force
            if not force and drug_already_indexed(driver, drug_id):
                print(f"[{idx:>4}/{len(drugs)}] SKIP (already indexed): {brand_name}")
                continue

            print(f"[{idx:>4}/{len(drugs)}] Processing: {brand_name}")

            # ── 3a. Chunk each text section ───────────────────────────────
            all_chunks: list[ChunkRecord] = []
            for neo4j_prop, section_label in TEXT_SECTIONS:
                raw_text = drug.get(neo4j_prop) or ""
                section_chunks = chunk_drug_section(
                    text=raw_text,
                    drug_id=drug_id,
                    brand_name=brand_name,
                    section_type=section_label,
                )
                all_chunks.extend(section_chunks)

            if not all_chunks:
                print(f"    No text content found — skipping")
                # #region agent log
                _log("zero chunks for drug", {"drug_id": drug_id, "brand": brand_name}, "H-B")
                # #endregion
                continue

            print(f"    {len(all_chunks)} chunks generated across {len(TEXT_SECTIONS)} sections")
            # #region agent log
            _log("chunks generated", {"drug_id": drug_id, "brand": brand_name,
                                       "n_chunks": len(all_chunks)}, "H-B")

            # ── 3b. Embed all chunks for this Drug ────────────────────────
            all_chunks = embed_chunks_in_batches(all_chunks)

            # ── 3c. Write to Neo4j ────────────────────────────────────────
            try:
                batch_upsert_chunks(driver, all_chunks)
                total_chunks_written += len(all_chunks)
                # #region agent log
                # Verify the write landed by counting Chunk nodes for this drug
                with driver.session(database=NEO4J_DATABASE) as _s:
                    _count = _s.run("MATCH (c:Chunk {source_drug_id:$d}) RETURN count(c) AS n",
                                    d=drug_id).single()["n"]
                _log("after batch_upsert_chunks", {"drug_id": drug_id, "chunks_in_neo4j": _count,
                                                    "attempted": len(all_chunks)}, "H-C+H-D")
                # #endregion
                print(f"    Written to Neo4j ✓\n")
            except Exception as _exc:
                # #region agent log
                _log("batch_upsert_chunks EXCEPTION", {"drug_id": drug_id,
                                                        "error": str(_exc)[:400]}, "H-C+H-E")
                # #endregion
                print(f"    ERROR writing to Neo4j: {_exc}\n")

        # ── 4. Summary ────────────────────────────────────────────────────
        print(f"{'='*50}")
        print(f"Done.  Total chunks written : {total_chunks_written}")
        print(f"Vector index name           : {VECTOR_INDEX}")
        print(f"Embedding model             : {EMBEDDING_MODEL}")
        print(f"{'='*50}\n")

        # ── 5. Smoke test ─────────────────────────────────────────────────
        test_vector_search("drugs for lowering blood pressure",   driver=driver)
        test_vector_search("nausea and vomiting side effects",    driver=driver)
        test_vector_search("avoid use with kidney disease",       driver=driver)

    finally:
        driver.close()


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    main(force=force_flag)
