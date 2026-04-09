from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_openai import OpenAIEmbeddings
from neo4j import GraphDatabase

from app.chat import router as chat_router
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise shared resources on startup; close them on shutdown."""
    app.state.driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    app.state.embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.resolved_api_key,
    )
    yield
    app.state.driver.close()


app = FastAPI(
    title="MedRelate AI",
    description="Graph RAG-powered pharmaceutical Q&A API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/api")


@app.get("/health")
async def health():
    return {"status": "ok"}
