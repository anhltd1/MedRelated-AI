from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── OpenAI — Embeddings only ──────────────────────────────────────────────
    openai_api_key: str = ""
    llm_api_key: str = ""           # legacy fallback from preprocessing pipeline

    # ── Anthropic — Chat / Generator model ───────────────────────────────────
    anthropic_api_key: str = ""

    # ── Neo4j ─────────────────────────────────────────────────────────────────
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"

    # ── Models ────────────────────────────────────────────────────────────────
    embedding_model: str = "text-embedding-3-small"   # always OpenAI
    chat_model: str = "claude-3-haiku-20240307"        # always Anthropic
    vector_index: str = "drug_content_index"

    # ── Two-Stage Retrieval ───────────────────────────────────────────────────
    # Stage 1: broad vector search — fetch this many candidates from Neo4j.
    vector_top_k: int = 20
    # Stage 2: re-ranker keeps only the best N chunks before graph expansion.
    rerank_top_k: int = 5
    # Cohere re-ranker key; leave blank to use the local CrossEncoder fallback.
    cohere_api_key: str = ""

    # Legacy alias kept so evaluator.py and any external callers still work.
    @property
    def top_k_chunks(self) -> int:
        return self.rerank_top_k

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def resolved_api_key(self) -> str:
        """OpenAI key for embeddings — prefers OPENAI_API_KEY, falls back to LLM_API_KEY."""
        return self.openai_api_key or self.llm_api_key


settings = Settings()
