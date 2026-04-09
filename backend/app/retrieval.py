"""
Hybrid Retrieval:
  Step A — Vector search: embed query → top-K Chunk nodes via Neo4j vector index.
  Step B — Graph expansion: Chunk → Drug → Disease / SideEffect / Ingredient / Interactions.
  Step C — Context assembly: unified string passed to the LLM.
"""

import asyncio
from typing import Any

from langchain_openai import OpenAIEmbeddings
from neo4j import Driver

from app.config import Settings

# ── Cypher ─────────────────────────────────────────────────────────────────────
_HYBRID_CYPHER = """
CALL db.index.vector.queryNodes($index, $top_k, $embedding)
YIELD node AS chunk, score
MATCH (chunk)-[:PART_OF]->(d:Drug)
OPTIONAL MATCH (d)-[:TREATS]->(dis:Disease)
OPTIONAL MATCH (d)-[:HAS_SIDE_EFFECT]->(se:SideEffect)
OPTIONAL MATCH (d)-[:CONTAINS]->(i:Ingredient)
OPTIONAL MATCH (d)-[:INTERACTS_WITH]->(d2:Drug)
RETURN
    chunk.text          AS chunk_text,
    chunk.section_type  AS section_type,
    score,
    d.id                AS drug_id,
    d.brand_name        AS brand_name,
    d.generic_name      AS generic_name,
    d.drug_class        AS drug_class,
    collect(DISTINCT dis.name)     AS diseases,
    collect(DISTINCT se.name)      AS side_effects,
    collect(DISTINCT i.name)       AS ingredients,
    collect(DISTINCT d2.brand_name) AS interactions
ORDER BY score DESC
"""


def _run_neo4j_query(
    driver: Driver,
    query_vector: list[float],
    cfg: Settings,
) -> list[dict]:
    with driver.session(database=cfg.neo4j_database) as session:
        return session.run(
            _HYBRID_CYPHER,
            index=cfg.vector_index,
            top_k=cfg.top_k_chunks,
            embedding=query_vector,
        ).data()


async def search_knowledge_graph(
    query_text: str,
    driver: Driver,
    embeddings: OpenAIEmbeddings,
    cfg: Settings,
) -> dict[str, Any]:
    """
    Returns {"context": str, "sources": list[dict]}.
    """
    # Step A — embed (async)
    query_vector: list[float] = await embeddings.aembed_query(query_text)

    # Step B — graph query (sync driver → thread pool)
    rows: list[dict] = await asyncio.to_thread(
        _run_neo4j_query, driver, query_vector, cfg
    )

    # Step C — assemble context + source cards
    context_parts: list[str] = []
    sources: list[dict] = []
    seen_drug_ids: set[str] = set()

    for row in rows:
        drug_id: str = row.get("drug_id") or ""
        brand: str = row.get("brand_name") or "Unknown"
        section: str = row.get("section_type") or "general"

        context_parts.append(f"[{brand} – {section}]\n{row['chunk_text']}")

        if drug_id not in seen_drug_ids:
            seen_drug_ids.add(drug_id)
            sources.append(
                {
                    "brand_name": brand,
                    "generic_name": row.get("generic_name") or "",
                    "drug_class": row.get("drug_class") or "",
                    "diseases": [d for d in (row.get("diseases") or []) if d],
                    "side_effects": [s for s in (row.get("side_effects") or []) if s][:10],
                    "ingredients": [i for i in (row.get("ingredients") or []) if i],
                    "interactions": [x for x in (row.get("interactions") or []) if x][:5],
                    "score": round(float(row.get("score") or 0), 4),
                }
            )

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant context found."
    # `chunks` is the flat list of individual chunk strings — used by the evaluator
    # for RAGAS which requires contexts as list[str], not a single joined string.
    return {"context": context, "chunks": context_parts, "sources": sources}
