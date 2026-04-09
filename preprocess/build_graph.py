import os
import json
from pathlib import Path
from neo4j import GraphDatabase, Driver
from neo4j.exceptions import ServiceUnavailable, AuthError
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
INPUT_FILE = SCRIPT_DIR / "data" / "drug_processed_data.json"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


# ── Schema: constraints & indexes ───────────────────────────────────────────
CONSTRAINT_QUERIES = [
    # Unique constraints (also create indexes automatically)
    "CREATE CONSTRAINT drug_id IF NOT EXISTS FOR (d:Drug) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT ingredient_name IF NOT EXISTS FOR (i:Ingredient) REQUIRE i.name IS UNIQUE",
    "CREATE CONSTRAINT disease_name IF NOT EXISTS FOR (dis:Disease) REQUIRE dis.name IS UNIQUE",
    "CREATE CONSTRAINT side_effect_name IF NOT EXISTS FOR (s:SideEffect) REQUIRE s.name IS UNIQUE",
    # Extra index on Drug.brand_name for fast name-based lookups
    "CREATE INDEX drug_brand_name IF NOT EXISTS FOR (d:Drug) ON (d.brand_name)",
]


def create_schema(driver: Driver) -> None:
    with driver.session(database=NEO4J_DATABASE) as session:
        for cypher in CONSTRAINT_QUERIES:
            session.run(cypher)
    print("Schema constraints and indexes verified.\n")


# ── Name-to-ID lookup (for cross-referencing interacting drugs) ─────────────
def build_name_lookup(records: list[dict]) -> dict[str, str]:
    """Return {normalized_name: drug_id} for all real Drug records."""
    lookup: dict[str, str] = {}
    for r in records:
        drug_id = r.get("drug_id", "").strip()
        if not drug_id:
            continue
        for field in ("brand_name", "generic_name"):
            name = (r.get(field) or "").strip().lower()
            if name:
                lookup[name] = drug_id
    return lookup


# ── Cypher write functions ───────────────────────────────────────────────────

def _upsert_drug_node(tx, record: dict) -> None:
    """MERGE a Drug node, setting all properties on create OR update."""
    cypher = """
    MERGE (d:Drug {id: $id})
    SET d.brand_name        = $brand_name,
        d.generic_name      = $generic_name,
        d.drug_class        = $drug_class,
        d.route             = $route,
        d.indications       = $indications,
        d.contraindications = $contraindications,
        d.adverse_reactions = $adverse_reactions,
        d.interactions      = $interactions
    """
    tx.run(
        cypher,
        id=record["drug_id"],
        brand_name=record.get("brand_name", ""),
        generic_name=record.get("generic_name", ""),
        drug_class=record.get("drug_class", ""),
        route=record.get("route", ""),
        # Prefer clean LLM output; fall back to raw text
        indications=record.get("clean_indications") or record.get("raw_indications", ""),
        contraindications=record.get("clean_contraindications") or record.get("raw_contraindications", ""),
        adverse_reactions=record.get("raw_adverse_reactions", ""),
        interactions=record.get("raw_interactions", ""),
    )


def _upsert_contains(tx, drug_id: str, ingredient_name: str) -> None:
    """(:Drug)-[:CONTAINS]->(:Ingredient) using generic_name as ingredient."""
    name = ingredient_name.strip().lower()
    if not name:
        return
    cypher = """
    MATCH  (d:Drug {id: $drug_id})
    MERGE  (i:Ingredient {name: $name})
    MERGE  (d)-[:CONTAINS]->(i)
    """
    tx.run(cypher, drug_id=drug_id, name=name)


def _upsert_treats(tx, drug_id: str, disease_name: str) -> None:
    """(:Drug)-[:TREATS]->(:Disease) using target_disease."""
    name = disease_name.strip().lower()
    if not name:
        return
    cypher = """
    MATCH  (d:Drug {id: $drug_id})
    MERGE  (dis:Disease {name: $name})
    MERGE  (d)-[:TREATS]->(dis)
    """
    tx.run(cypher, drug_id=drug_id, name=name)


def _upsert_side_effects(tx, drug_id: str, side_effects: list[str]) -> None:
    """(:Drug)-[:HAS_SIDE_EFFECT]->(:SideEffect) for each extracted side effect."""
    for raw_effect in side_effects:
        effect = raw_effect.strip().lower()
        if not effect:
            continue
        cypher = """
        MATCH  (d:Drug {id: $drug_id})
        MERGE  (s:SideEffect {name: $name})
        MERGE  (d)-[:HAS_SIDE_EFFECT]->(s)
        """
        tx.run(cypher, drug_id=drug_id, name=effect)


def _upsert_interactions(
    tx, drug_id: str, interacting_drugs: list[str], name_lookup: dict[str, str]
) -> None:
    """
    (:Drug)-[:INTERACTS_WITH]->(:Drug)

    Strategy:
    1. If the drug name matches a real Drug in our dataset  → link to that node.
    2. Otherwise → MERGE a lightweight reference node (id = "ref_<name>") and link to it.
       This avoids phantom nodes masquerading as full Drug records.
    """
    for raw_name in interacting_drugs:
        normalized = raw_name.strip().lower()
        if not normalized:
            continue

        target_id = name_lookup.get(normalized)

        if target_id and target_id != drug_id:
            # Link to existing Drug node
            cypher = """
            MATCH (d:Drug  {id: $drug_id})
            MATCH (d2:Drug {id: $target_id})
            MERGE (d)-[:INTERACTS_WITH]->(d2)
            """
            tx.run(cypher, drug_id=drug_id, target_id=target_id)
        else:
            # Create / reuse a reference node for drugs not in our dataset
            ref_id = f"ref_{normalized}"
            cypher = """
            MATCH  (d:Drug {id: $drug_id})
            MERGE  (d2:Drug {id: $ref_id})
            ON CREATE SET d2.brand_name    = $drug_name,
                          d2.is_reference  = true
            MERGE  (d)-[:INTERACTS_WITH]->(d2)
            """
            tx.run(cypher, drug_id=drug_id, ref_id=ref_id, drug_name=normalized)


# ── Main ────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=== MedRelate AI — Graph Builder (Step 3) ===\n")

    if not NEO4J_PASSWORD:
        raise ValueError("NEO4J_PASSWORD is not set in .env")
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    # ── Load processed data ────────────────────────────────────────────────
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)
    print(f"Loaded {len(records)} records from {INPUT_FILE}\n")

    name_lookup = build_name_lookup(records)
    print(f"Name lookup built: {len(name_lookup)} name → id entries\n")

    # ── Connect to Neo4j ───────────────────────────────────────────────────
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        driver.verify_connectivity()
        print(f"Connected to Neo4j at {NEO4J_URI}\n")
    except ServiceUnavailable as e:
        raise SystemExit(f"Cannot reach Neo4j at {NEO4J_URI}: {e}")
    except AuthError as e:
        raise SystemExit(f"Neo4j auth failed — check NEO4J_USER / NEO4J_PASSWORD: {e}")

    try:
        # ── Create schema ──────────────────────────────────────────────────
        create_schema(driver)

        # ── Process each drug record ───────────────────────────────────────
        total = len(records)
        for idx, record in enumerate(records, start=1):
            drug_id = record.get("drug_id", "")
            brand_name = record.get("brand_name", "N/A")
            print(f"[{idx:>4}/{total}] {brand_name}")

            with driver.session(database=NEO4J_DATABASE) as session:

                # 1. Drug node
                session.execute_write(_upsert_drug_node, record)

                # 2. (:Drug)-[:CONTAINS]->(:Ingredient)
                session.execute_write(
                    _upsert_contains, drug_id, record.get("generic_name", "")
                )

                # 3. (:Drug)-[:TREATS]->(:Disease)
                session.execute_write(
                    _upsert_treats, drug_id, record.get("target_disease", "")
                )

                # 4. (:Drug)-[:HAS_SIDE_EFFECT]->(:SideEffect)
                side_effects = record.get("side_effects", [])
                if isinstance(side_effects, list) and side_effects:
                    session.execute_write(_upsert_side_effects, drug_id, side_effects)

                # 5. (:Drug)-[:INTERACTS_WITH]->(:Drug)
                interacting = record.get("interacting_drugs", [])
                if isinstance(interacting, list) and interacting:
                    session.execute_write(
                        _upsert_interactions, drug_id, interacting, name_lookup
                    )

        print(f"\n=== Graph Build Complete ===")
        print(f"Nodes and relationships written to Neo4j database '{NEO4J_DATABASE}'")
        print(f"Neo4j Browser UI → http://localhost:7474")
        print(
            "\nSample queries to explore the graph:\n"
            "  MATCH (d:Drug)-[:TREATS]->(dis:Disease) RETURN d, dis LIMIT 25\n"
            "  MATCH (d:Drug)-[:HAS_SIDE_EFFECT]->(s:SideEffect) RETURN d.brand_name, s.name LIMIT 25\n"
            "  MATCH (d:Drug)-[:INTERACTS_WITH]->(d2:Drug) RETURN d.brand_name, d2.brand_name LIMIT 25\n"
        )

    finally:
        driver.close()


if __name__ == "__main__":
    main()
