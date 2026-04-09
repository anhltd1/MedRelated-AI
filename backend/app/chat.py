"""
/api/chat  — streaming SSE endpoint.

SSE event protocol:
  event: sources   data: {"drugs": [...]}
  event: token     data: {"content": "..."}
  event: error     data: {"message": "..."}
  event: done      data: {}

Architecture note
-----------------
Embeddings  → OpenAI  (text-embedding-3-small)   — high-quality dense vectors
Generator   → Anthropic Claude                    — superior instruction-following
                                                    and low hallucination rate

Claude responds best to XML-structured prompts, so the system prompt uses
<rules> and <context> tags instead of numbered plain-text lists.
"""

import json
from typing import AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.config import settings
from app.rag_service import retrieve_and_rerank

router = APIRouter()

# ── System prompt (XML-structured for Claude) ────────────────────────────────
# Claude processes XML tags natively and treats them as hard constraints,
# which maximises Faithfulness and eliminates hallucination on medical data.
_SYSTEM_PROMPT = """\
You are MedRelate AI, a pharmaceutical data analysis expert.
Your task is to answer the user's question based SOLELY on the documents \
provided inside the <context> tag.

<rules>
1. Never use outside knowledge or draw your own inferences.
2. If the <context> does not contain enough information to answer, reply with \
exactly: "The current medical data in the system does not address this topic."
3. You MUST cite the drug name or active ingredient whenever you state a fact \
(e.g. "According to the data for **Amlodipine (Norvasc)**...").
4. Format your answer clearly: use bullet lists, bold key terms, and concise \
paragraphs.
5. End every response with this disclaimer on its own line:
   > ⚠️ *For reference only. Always consult a licensed physician or pharmacist \
before taking any medication.*
</rules>

<context>
{context}
</context>"""


# ── Request schema ────────────────────────────────────────────────────────────
class HistoryMessage(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = []


# ── SSE helpers ───────────────────────────────────────────────────────────────
def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ── Route ─────────────────────────────────────────────────────────────────────
@router.post("/chat")
async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    driver     = request.app.state.driver
    embeddings = request.app.state.embeddings

    async def generate() -> AsyncGenerator[str, None]:
        try:
            # ── Step 1: Two-Stage Retrieval ───────────────────────────────────
            # Stage 1 (vector) → Stage 2 (re-rank) → Stage 3 (graph expansion)
            retrieval = await retrieve_and_rerank(
                query_text=body.message,
                driver=driver,
                embeddings=embeddings,
                cfg=settings,
            )
            yield _sse("sources", {"drugs": retrieval["sources"]})

            # ── Step 2: Build message chain ───────────────────────────────────
            # temperature=0 → deterministic, fact-bound answers (critical for
            # medical information where hallucination carries real risk).
            llm = ChatAnthropic(
                model=settings.chat_model,
                api_key=settings.anthropic_api_key,
                temperature=0,
                streaming=True,
            )

            messages: list = [
                SystemMessage(content=_SYSTEM_PROMPT.format(context=retrieval["context"]))
            ]

            # Keep last 3 turns (6 messages) of history
            for h in body.history[-6:]:
                if h.role == "user":
                    messages.append(HumanMessage(content=h.content))
                elif h.role == "assistant":
                    messages.append(AIMessage(content=h.content))

            messages.append(HumanMessage(content=body.message))

            # ── Step 3: Stream tokens ─────────────────────────────────────────
            async for chunk in llm.astream(messages):
                if chunk.content:
                    yield _sse("token", {"content": chunk.content})

            yield _sse("done", {})

        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering
            "Connection": "keep-alive",
        },
    )
