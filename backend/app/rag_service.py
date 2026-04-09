"""
backend/app/rag_service.py — Two-Stage Retrieval Pipeline
==========================================================

Addresses low Faithfulness / Context Recall scores by replacing the original
single-shot vector+graph query with a three-stage pipeline:

  Stage 1 — Broad Vector Search
      Query the Neo4j vector index for VECTOR_TOP_K candidate chunks.
      Only chunk text and the element ID are fetched here — lightweight.

  Stage 2 — Re-ranking
      Score each candidate against the user's query with a cross-attention
      re-ranker (Cohere API preferred; local CrossEncoder as fallback).
      Keep only the RERANK_TOP_K highest-scoring chunks.

  Stage 3 — Graph Expansion
      For the surviving chunks, traverse the knowledge graph:
        Chunk → Drug → Disease / SideEffect / Ingredient / Interactions
      Assemble a structured, citation-rich context block per drug.

Public API
----------
  retrieve_and_rerank(query_text, driver, embeddings, cfg) → dict
      Returns {"context": str, "chunks": list[str], "sources": list[dict]}
      — identical shape to the legacy search_knowledge_graph() so callers
        need no other changes.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from neo4j import Driver

from app.config import Settings


# ══════════════════════════════════════════════════════════════════════════════
# Cypher Queries
# ══════════════════════════════════════════════════════════════════════════════

# Stage 1 — fetch only chunk text + internal element ID (no graph joins).
# Keeping the query minimal reduces latency and Neo4j memory pressure.
_VECTOR_SEARCH_CYPHER = """
CALL db.index.vector.queryNodes($index, $top_k, $embedding)
YIELD node AS chunk, score
RETURN
    elementId(chunk)    AS chunk_id,
    chunk.text          AS chunk_text,
    chunk.section_type  AS section_type,
    score
ORDER BY score DESC
"""

# Stage 3 — given a list of element IDs (strings), traverse to Drug and its
# related entities.  UNWIND allows passing the whole list in one round-trip.
_GRAPH_EXPAND_CYPHER = """
UNWIND $chunk_ids AS cid
MATCH (chunk) WHERE elementId(chunk) = cid
MATCH (chunk)-[:PART_OF]->(d:Drug)
OPTIONAL MATCH (d)-[:TREATS]->(dis:Disease)
OPTIONAL MATCH (d)-[:HAS_SIDE_EFFECT]->(se:SideEffect)
OPTIONAL MATCH (d)-[:CONTAINS]->(i:Ingredient)
OPTIONAL MATCH (d)-[:INTERACTS_WITH]->(d2:Drug)
RETURN
    elementId(chunk)             AS chunk_id,
    chunk.text                   AS chunk_text,
    chunk.section_type           AS section_type,
    d.id                         AS drug_id,
    d.brand_name                 AS brand_name,
    d.generic_name               AS generic_name,
    d.drug_class                 AS drug_class,
    collect(DISTINCT dis.name)       AS diseases,
    collect(DISTINCT se.name)        AS side_effects,
    collect(DISTINCT i.name)         AS ingredients,
    collect(DISTINCT d2.brand_name)  AS interactions
"""


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — Re-ranking
# ══════════════════════════════════════════════════════════════════════════════

# Module-level cache for the CrossEncoder model (avoids reloading on every call).
_cross_encoder: Any = None


def _get_cross_encoder() -> Any:
    """Lazily load the CrossEncoder model and cache it for the process lifetime."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder  # type: ignore[import]
        # ms-marco-MiniLM-L-6-v2 ≈ 86 MB, good speed/quality trade-off.
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder


def _rerank_documents(
    docs: list[Document],
    query: str,
    cfg: Settings,
) -> list[Document]:
    """
    Score *docs* against *query* and return the top ``cfg.rerank_top_k`` docs.

    Priority order:
      1. Cohere Rerank API  — if ``COHERE_API_KEY`` is set and ``langchain-cohere``
                              is installed.
      2. HuggingFace CrossEncoder — local model, no API cost, needs
                              ``sentence-transformers`` installed.
      3. Vector-score passthrough — if neither library is available, simply
                              truncate the already-sorted Stage-1 list.
    """
    top_k = cfg.rerank_top_k

    # ── Option 1: Cohere ─────────────────────────────────────────────────────
    if cfg.cohere_api_key:
        try:
            from langchain_cohere import CohereRerank  # type: ignore[import]

            compressor = CohereRerank(
                cohere_api_key=cfg.cohere_api_key,
                model="rerank-english-v3.0",
                top_n=top_k,
            )
            # compress_documents returns a subset of the input Documents,
            # preserving all original metadata.
            reranked = compressor.compress_documents(docs, query)
            return list(reranked)
        except ImportError:
            pass  # langchain-cohere not installed — fall through

    # ── Option 2: HuggingFace CrossEncoder ───────────────────────────────────
    try:
        encoder = _get_cross_encoder()
        pairs = [(query, d.page_content) for d in docs]
        scores = encoder.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
        return [doc for _, doc in ranked[:top_k]]
    except ImportError:
        pass  # sentence-transformers not installed — fall through

    # ── Option 3: Passthrough (vector-score order, already sorted DESC) ──────
    return docs[:top_k]


# ══════════════════════════════════════════════════════════════════════════════
# Neo4j helpers (sync — executed in thread pool via asyncio.to_thread)
# ══════════════════════════════════════════════════════════════════════════════

def _run_vector_search(
    driver: Driver,
    query_vector: list[float],
    cfg: Settings,
) -> list[dict]:
    with driver.session(database=cfg.neo4j_database) as session:
        return session.run(
            _VECTOR_SEARCH_CYPHER,
            index=cfg.vector_index,
            top_k=cfg.vector_top_k,
            embedding=query_vector,
        ).data()


def _run_graph_expansion(
    driver: Driver,
    chunk_ids: list[str],
) -> list[dict]:
    if not chunk_ids:
        return []
    # Note: cfg not needed here — the query only uses the passed chunk_ids.
    with driver.session() as session:
        return session.run(
            _GRAPH_EXPAND_CYPHER,
            chunk_ids=chunk_ids,
        ).data()


# ══════════════════════════════════════════════════════════════════════════════
# Context assembly
# ══════════════════════════════════════════════════════════════════════════════

def _assemble_context(
    graph_rows: list[dict],
    reranked_docs: list[Document],
) -> tuple[list[str], list[dict]]:
    """
    Build one structured context block per reranked chunk and collect source
    cards for the frontend.

    Each block looks like:

        [Drug: Amlodipine (Norvasc) | Section: adverse_reactions]
        Treats: Hypertension, Chronic Stable Angina
        Side Effects: headache, oedema, flushing ...
        Active Ingredients: amlodipine besylate
        Drug Interactions: simvastatin, cyclosporine

        <raw chunk text>

    If graph expansion returned no row for a given chunk (rare schema mismatch),
    the plain chunk text is used as-is so context is never empty.
    """
    context_parts: list[str] = []
    sources: list[dict] = []
    seen_drug_ids: set[str] = set()

    row_by_chunk: dict[str, dict] = {r["chunk_id"]: r for r in graph_rows}

    for doc in reranked_docs:
        cid = doc.metadata.get("chunk_id", "")
        row = row_by_chunk.get(cid)

        if not row:
            # Fallback: graph expansion missed this chunk
            context_parts.append(doc.page_content)
            continue

        brand   = row.get("brand_name")   or "Unknown"
        generic = row.get("generic_name") or ""
        section = row.get("section_type") or "general"
        drug_id = row.get("drug_id")      or ""

        # ── Structured header with graph-enriched metadata ────────────────
        header = f"[Drug: {brand}" + (f" ({generic})" if generic else "") + f" | Section: {section}]"

        lines: list[str] = [header]

        diseases = [d for d in (row.get("diseases") or []) if d]
        if diseases:
            lines.append(f"Treats: {', '.join(diseases)}")

        side_effects = [s for s in (row.get("side_effects") or []) if s]
        if side_effects:
            lines.append(f"Side Effects: {', '.join(side_effects[:15])}")

        ingredients = [i for i in (row.get("ingredients") or []) if i]
        if ingredients:
            lines.append(f"Active Ingredients: {', '.join(ingredients)}")

        interactions = [x for x in (row.get("interactions") or []) if x]
        if interactions:
            lines.append(f"Drug Interactions: {', '.join(interactions[:5])}")

        lines.append("")          # blank separator before raw text
        lines.append(row["chunk_text"])

        context_parts.append("\n".join(lines))

        # ── Source card (de-duplicated per drug) ──────────────────────────
        if drug_id not in seen_drug_ids:
            seen_drug_ids.add(drug_id)
            sources.append({
                "brand_name":   brand,
                "generic_name": generic,
                "drug_class":   row.get("drug_class") or "",
                "diseases":     diseases,
                "side_effects": side_effects[:10],
                "ingredients":  ingredients,
                "interactions": interactions[:5],
                "score":        round(float(doc.metadata.get("score", 0)), 4),
            })

    return context_parts, sources


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

async def retrieve_and_rerank(
    query_text: str,
    driver: Driver,
    embeddings: OpenAIEmbeddings,
    cfg: Settings,
) -> dict[str, Any]:
    """
    Three-stage retrieval pipeline.

    Returns
    -------
    dict with keys:
      "context" : str          — single formatted string for the LLM prompt
      "chunks"  : list[str]    — individual context blocks (for RAGAS evaluation)
      "sources" : list[dict]   — drug cards for the frontend sources panel
    """

    # ── Stage 1: Broad Vector Search ─────────────────────────────────────────
    query_vector: list[float] = await embeddings.aembed_query(query_text)

    stage1_rows: list[dict] = await asyncio.to_thread(
        _run_vector_search, driver, query_vector, cfg
    )

    if not stage1_rows:
        return {"context": "No relevant context found.", "chunks": [], "sources": []}

    # Convert rows to LangChain Documents so the re-ranker has a standard interface.
    candidate_docs: list[Document] = [
        Document(
            page_content=row["chunk_text"],
            metadata={
                "chunk_id":     row["chunk_id"],
                "section_type": row.get("section_type") or "general",
                "score":        float(row.get("score") or 0),
            },
        )
        for row in stage1_rows
        if row.get("chunk_text")
    ]

    # ── Stage 2: Re-ranking ───────────────────────────────────────────────────
    # Runs in a thread because both Cohere HTTP calls and CrossEncoder inference
    # are blocking operations.
    reranked_docs: list[Document] = await asyncio.to_thread(
        _rerank_documents, candidate_docs, query_text, cfg
    )

    # ── Stage 3: Graph Expansion ──────────────────────────────────────────────
    chunk_ids: list[str] = [d.metadata["chunk_id"] for d in reranked_docs]

    graph_rows: list[dict] = await asyncio.to_thread(
        _run_graph_expansion, driver, chunk_ids
    )

    # ── Assemble final context ────────────────────────────────────────────────
    context_parts, sources = _assemble_context(graph_rows, reranked_docs)
    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."

    return {"context": context, "chunks": context_parts, "sources": sources}
