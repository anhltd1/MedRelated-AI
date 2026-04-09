#!/usr/bin/env python3
"""
backend/evaluator.py — MedRelate AI RAGAS Evaluation Module
============================================================
Standalone script that measures retrieval + generation quality using RAGAS.

Usage
-----
  # Generate a testset (20 questions) then evaluate immediately:
  python evaluator.py --generate-testset

  # Re-use a previously saved testset CSV:
  python evaluator.py --testset ../docs/evaluation_testset.csv

  # Pass questions directly on the CLI (quick smoke test):
  python evaluator.py --questions \
      "What are the side effects of amlodipine?" \
      "Which drugs treat hypertension?"

  # Default (no flags): re-uses saved testset or falls back to 5 built-in questions:
  python evaluator.py

Outputs
-------
  docs/evaluation_testset.csv   — generated test questions + ground truths
  docs/evaluation_report.csv    — per-question RAGAS scores + retrieved drugs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

# ── Local imports (add backend/ to sys.path so `app` package is importable) ───
sys.path.insert(0, str(Path(__file__).parent))

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from neo4j import GraphDatabase

from app.config import settings
from app.rag_service import retrieve_and_rerank

# ── RAGAS 0.2.6 ───────────────────────────────────────────────────────────────
# Singletons — no instantiation needed, LLM is passed to evaluate() directly.
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent.parent
DATA_PATH = _ROOT / "preprocess" / "data" / "drug_processed_data.json"
DOCS_DIR = _ROOT / "docs"
TESTSET_CSV = DOCS_DIR / "evaluation_testset.csv"
REPORT_CSV = DOCS_DIR / "evaluation_report.csv"

# ── Config ────────────────────────────────────────────────────────────────────
FAITHFULNESS_THRESHOLD = 0.8
# Use a high-quality model as the RAGAS judge — separate from the chatbot model.
EVAL_LLM_MODEL = "gpt-4o"

# System prompt — must mirror chat.py exactly so the evaluator measures the
# same production behaviour (XML format optimised for Claude).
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

# Built-in fallback questions when no testset is available
_DEFAULT_QUESTIONS = [
    "What are the common side effects of amlodipine?",
    "Which drugs are used to treat hypertension?",
    "What is metformin prescribed for?",
    "Are there any known drug interactions with lisinopril?",
    "What are the contraindications of aspirin?",
]


# ══════════════════════════════════════════════════════════════════════════════
# 1 · DOCUMENT LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_drug_documents() -> list[Document]:
    """
    Convert drug_processed_data.json into LangChain Documents.
    Each drug becomes one Document whose content is a concatenation of all its
    text sections — used as the knowledge base for TestsetGenerator.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Drug data not found at {DATA_PATH}")

    with open(DATA_PATH, encoding="utf-8") as fh:
        drugs: list[dict] = json.load(fh)

    docs: list[Document] = []
    for drug in drugs:
        brand = drug.get("brand_name") or drug.get("generic_name") or "Unknown Drug"

        # Key names confirmed from runtime probe: raw_* keys hold the full text
        sections: dict[str, str] = {
            "indications":       drug.get("raw_indications") or drug.get("clean_indications") or "",
            "adverse_reactions": drug.get("raw_adverse_reactions") or "",
            "interactions":      drug.get("raw_interactions") or "",
            "contraindications": drug.get("raw_contraindications") or drug.get("clean_contraindications") or "",
        }

        body = "\n\n".join(
            f"[{sec.upper()}]\n{text.strip()}"
            for sec, text in sections.items()
            if isinstance(text, str) and text.strip()
        )

        if body.strip():
            docs.append(
                Document(
                    page_content=body,
                    metadata={
                        "brand_name": brand,
                        "drug_class": drug.get("drug_class", ""),
                        "source": "openFDA",
                    },
                )
            )

    print(f"  Loaded {len(docs)} drug documents from {DATA_PATH.name}")
    return docs


# ══════════════════════════════════════════════════════════════════════════════
# 2 · TESTSET GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_testset(
    n_questions: int = 20,
    output_path: Path = TESTSET_CSV,
) -> pd.DataFrame:
    """
    Generate a diverse testset (simple / reasoning / multi_context questions)
    using RAGAS TestsetGenerator.  Saves the result to `output_path` and
    returns a DataFrame with at minimum the columns: question, ground_truth.
    """
    print(f"\n[Testset Generation]  n={n_questions}  model={EVAL_LLM_MODEL}")
    docs = load_drug_documents()

    api_key = settings.resolved_api_key
    gen_llm = ChatOpenAI(model=EVAL_LLM_MODEL, api_key=api_key, temperature=0)
    embed   = OpenAIEmbeddings(model=settings.embedding_model, api_key=api_key)

    # RAGAS 0.2.x: evolutions removed — uses synthesizers-based TestsetGenerator.
    from ragas.testset import TestsetGenerator
    from ragas.run_config import RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(gen_llm),
        embedding_model=LangchainEmbeddingsWrapper(embed),
    )

    # Keep only docs above RAGAS's 100-token minimum; sample + truncate for TPM limits.
    import random as _rand
    MIN_TOKENS        = 150
    MAX_DOCS          = 10    # 10 docs × 400 words ≈ 5k tokens
    MAX_WORDS_PER_DOC = 400

    docs_ok = [d for d in docs if len(d.page_content.split()) > MIN_TOKENS]
    if len(docs_ok) > MAX_DOCS:
        _rand.seed(42)
        docs_ok = _rand.sample(docs_ok, MAX_DOCS)
    for _d in docs_ok:
        words = _d.page_content.split()
        if len(words) > MAX_WORDS_PER_DOC:
            _d.page_content = " ".join(words[:MAX_WORDS_PER_DOC]) + "\n[truncated]"

    print(f"  Using {len(docs_ok)} docs (≤{MAX_WORDS_PER_DOC} words each) to stay within TPM limits")

    run_cfg = RunConfig(max_retries=10, max_wait=120, timeout=300)
    testset = generator.generate_with_langchain_docs(
        documents=docs_ok,
        testset_size=n_questions,
        run_config=run_cfg,
    )
    df = testset.to_pandas()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  ✓ Saved {len(df)} test cases → {output_path}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3 · ANSWER GENERATION  (one question at a time)
# ══════════════════════════════════════════════════════════════════════════════

async def _answer_question(
    question: str,
    driver,
    embed_model: OpenAIEmbeddings,
    answer_llm: ChatOpenAI,
) -> dict:
    """
    Retrieve context from the knowledge graph, then generate an LLM answer.
    Returns a dict ready to be inserted into the evaluation Dataset.
    """
    retrieval = await retrieve_and_rerank(
        query_text=question,
        driver=driver,
        embeddings=embed_model,
        cfg=settings,
    )

    # `retrieval["chunks"]` is a list[str] — each item is one chunk text.
    # RAGAS expects `contexts` to be list[str], not a joined blob.
    context_list: list[str] = retrieval.get("chunks") or [retrieval["context"]]
    if not context_list:
        context_list = ["No relevant context found."]

    # Generate answer with the same prompt used in production (chat.py)
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT.format(context=retrieval["context"])),
        HumanMessage(content=question),
    ]
    response = await answer_llm.ainvoke(messages)

    return {
        "question": question,
        "answer":   response.content,
        "contexts": context_list,
        "sources":  retrieval["sources"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4 · EVALUATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

async def evaluate_medrelate(
    questions: list[str],
    ground_truths: Optional[list[str]] = None,
    eval_llm_model: str = EVAL_LLM_MODEL,
    eval_pause: int = 20,
) -> dict:
    """
    Full RAGAS evaluation pipeline.

    Args:
        questions:     List of test questions to evaluate.
        ground_truths: Optional reference answers.  When provided, enables the
                       context_precision and context_recall metrics.
        eval_llm_model: Model used as RAGAS judge LLM (default: gpt-4o).
        eval_pause:    Seconds to sleep between scoring each row.  Spreading
                       calls over time is the safest way to stay within GPT-4o's
                       30k TPM quota without sacrificing model quality.

    Returns:
        {"result": _CombinedResult, "rows": list[dict]}
    """
    print(f"\n[Evaluation]  {len(questions)} questions  |  judge: {eval_llm_model}")

    api_key = settings.resolved_api_key

    # ── Shared resources ────────────────────────────────────────────────────
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    embed_model = OpenAIEmbeddings(model=settings.embedding_model, api_key=api_key)
    # Generator uses Claude — mirrors production exactly so RAGAS scores are meaningful.
    answer_llm = ChatAnthropic(
        model=settings.chat_model,
        api_key=settings.anthropic_api_key,
        temperature=0,
    )

    # ── Generate answers ─────────────────────────────────────────────────────
    # A short pause between questions prevents hitting the OpenAI embedding
    # TPM limit (text-embedding-3-small is called once per question).
    ANSWER_PAUSE_SECONDS = 3

    rows: list[dict] = []
    for idx, q in enumerate(questions, 1):
        prefix = f"  [{idx:>2}/{len(questions)}]"
        print(f"{prefix} {q[:75]}{'…' if len(q) > 75 else ''}")
        try:
            row = await _answer_question(q, driver, embed_model, answer_llm)
        except Exception as exc:
            warnings.warn(f"Question {idx} failed: {exc}")
            row = {"question": q, "answer": "", "contexts": [""], "sources": []}
        rows.append(row)
        if idx < len(questions):
            time.sleep(ANSWER_PAUSE_SECONDS)

    driver.close()

    # ── Judge LLM / embeddings passed directly to evaluate() ────────────────
    # RAGAS 0.2.x: metrics are singletons; LLM/embeddings injected at evaluate().
    print(f"\n  Running RAGAS evaluate()  (this calls {eval_llm_model} repeatedly)…")
    judge_llm   = ChatOpenAI(model=eval_llm_model, api_key=api_key, temperature=0)
    judge_embed = OpenAIEmbeddings(model=settings.embedding_model, api_key=api_key)

    # ── Decide which metrics to run ──────────────────────────────────────────
    has_ground_truth = (
        ground_truths is not None
        and len(ground_truths) == len(rows)
        and any(gt.strip() for gt in ground_truths)
    )

    if has_ground_truth:
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        print("\n  ground_truth provided → running all 4 RAGAS metrics")
    else:
        metrics = [faithfulness, answer_relevancy]
        print("\n  no ground_truth → running faithfulness + answer_relevancy")

    # ── RunConfig: automatic retry + exponential backoff on 429s ────────────
    from ragas.run_config import RunConfig
    run_cfg = RunConfig(
        max_retries=5,
        max_wait=60,
        timeout=120,
    )

    # ── Row-by-row evaluation with sleep between rows ────────────────────────
    # Evaluating the full dataset at once fires all metric × question calls
    # simultaneously, which exceeds GPT-4o's 30k TPM quota almost immediately.
    # By evaluating one row at a time and sleeping between rows we spread the
    # token usage evenly over time — no quality trade-off, just slower.
    print(f"\n  Evaluating row-by-row (pause={eval_pause}s between rows) …")
    print(f"  Estimated total time: ~{len(rows) * eval_pause // 60}m "
          f"{len(rows) * eval_pause % 60}s")

    result_dfs: list[pd.DataFrame] = []

    for i, row in enumerate(rows):
        single_dict: dict = {
            "question": [row["question"]],
            "answer":   [row["answer"]],
            "contexts": [row["contexts"]],
        }
        if has_ground_truth and ground_truths is not None:
            single_dict["ground_truth"] = [ground_truths[i]]

        single_ds = Dataset.from_dict(single_dict)
        print(f"  [{i+1:>2}/{len(rows)}] scoring …", end=" ", flush=True)
        try:
            r = evaluate(
                single_ds,
                metrics=metrics,
                llm=judge_llm,
                embeddings=judge_embed,
                run_config=run_cfg,
                raise_exceptions=False,
            )
            result_dfs.append(r.to_pandas())
            print("done")
        except Exception as exc:
            warnings.warn(f"RAGAS row {i+1} failed: {exc}")
            nan_row: dict = {
                "question": [row["question"]],
                "answer":   [row["answer"]],
                "contexts": [str(row["contexts"])],
            }
            for m in metrics:
                nan_row[getattr(m, "name", str(m))] = [float("nan")]
            result_dfs.append(pd.DataFrame(nan_row))
            print(f"failed ({exc})")

        if i < len(rows) - 1:
            print(f"       sleeping {eval_pause}s …")
            time.sleep(eval_pause)

    combined_df = pd.concat(result_dfs, ignore_index=True)

    class _CombinedResult:
        """Minimal wrapper so save_report() can call result.to_pandas() as usual."""
        def to_pandas(self) -> pd.DataFrame:
            return combined_df

    return {"result": _CombinedResult(), "rows": rows}


# ══════════════════════════════════════════════════════════════════════════════
# 5 · REPORT & VISUALIZATION
# ══════════════════════════════════════════════════════════════════════════════

def save_report(result, rows: list[dict]) -> pd.DataFrame:
    """
    Persist the per-question RAGAS scores to CSV and print a summary table.
    Emits a HIGH RISK warning if faithfulness falls below the threshold.
    """
    df: pd.DataFrame = result.to_pandas()

    # Attach retrieved drug names for human-readable traceability
    df.insert(
        len(df.columns),
        "retrieved_drugs",
        [", ".join(s["brand_name"] for s in r["sources"]) for r in rows],
    )

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_CSV, index=False)

    # ── Console summary ──────────────────────────────────────────────────────
    skip_cols = {"question", "answer", "contexts", "ground_truth", "retrieved_drugs"}
    # Only include numeric columns to avoid TypeError on string columns RAGAS may add
    metric_cols = [c for c in df.columns if c not in skip_cols and pd.api.types.is_numeric_dtype(df[c])]

    width = 55
    print("\n" + "═" * width)
    print(f"  {'RAGAS EVALUATION SUMMARY':^{width - 4}}")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M'):^{width - 4}}")
    print("═" * width)

    averages: dict[str, float] = {}
    for col in metric_cols:
        avg = float(df[col].mean())
        averages[col] = avg
        filled = int(avg * 20)
        bar = "█" * filled + "░" * (20 - filled)
        print(f"  {col:<22} {bar}  {avg:.4f}")

    print("═" * width)
    print(f"  Report saved → {REPORT_CSV}")

    # ── Faithfulness warning ─────────────────────────────────────────────────
    faith = averages.get("faithfulness")
    if faith is not None and faith < FAITHFULNESS_THRESHOLD:
        print(
            f"\n  ⚠️  WARNING: High Risk of Hallucination\n"
            f"     faithfulness = {faith:.4f}  (threshold = {FAITHFULNESS_THRESHOLD})\n"
            f"     Recommended actions:\n"
            f"       • Increase top_k_chunks in settings (currently {settings.top_k_chunks})\n"
            f"       • Re-run vector indexing to improve chunk quality\n"
            f"       • Review the system prompt in chat.py\n"
        )

    return df


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MedRelate AI — RAGAS Evaluation Module",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--generate-testset",
        action="store_true",
        help="Generate a new testset with RAGAS TestsetGenerator, then evaluate",
    )
    src.add_argument(
        "--testset",
        metavar="PATH",
        help="Path to an existing testset CSV (must have a 'question' column)",
    )
    src.add_argument(
        "--questions",
        nargs="+",
        metavar="Q",
        help="One or more question strings to evaluate directly",
    )

    parser.add_argument(
        "--n", type=int, default=20,
        help="Number of questions to generate (only with --generate-testset, default: 20)",
    )
    parser.add_argument(
        "--eval-model", default=EVAL_LLM_MODEL,
        help=(
            f"RAGAS judge LLM (default: {EVAL_LLM_MODEL}). "
            "Use --eval-model gpt-4o-mini if you hit the gpt-4o TPM rate limit "
            "(5x higher quota, slight quality trade-off)."
        ),
    )
    parser.add_argument(
        "--eval-pause", type=int, default=20,
        metavar="SECONDS",
        help=(
            "Seconds to sleep between scoring each question (default: 20). "
            "Increase this if you keep hitting the GPT-4o 30k TPM rate limit. "
            "A value of 20s gives ~3 questions/minute, well within free-tier limits."
        ),
    )
    args = parser.parse_args()

    # ── Helpers to extract questions/ground_truths from any RAGAS CSV version ──
    def _extract_from_df(df: pd.DataFrame) -> tuple[list[str], list[str] | None]:
        """Extract questions and optional ground_truths from any RAGAS-generated CSV.

        Handles all RAGAS column naming schemes:
          - 0.1.x / 0.2.x: question, ground_truth
          - 0.4.x:          user_input, reference
        """
        q_col  = next((c for c in ("question", "user_input")     if c in df.columns), None)
        gt_col = next((c for c in ("ground_truth", "reference")  if c in df.columns), None)
        if q_col is None:
            sys.exit(f"ERROR: CSV has no question/user_input column. Found: {list(df.columns)}")
        qs  = df[q_col].tolist()
        gts = df[gt_col].fillna("").tolist() if gt_col else None
        return qs, gts

    # ── Resolve question source ──────────────────────────────────────────────
    questions: list[str]
    ground_truths: list[str] | None = None

    if args.generate_testset:
        df = generate_testset(n_questions=args.n)
        questions, ground_truths = _extract_from_df(df)

    elif args.testset:
        df = pd.read_csv(args.testset)
        questions, ground_truths = _extract_from_df(df)

    elif args.questions:
        questions = list(args.questions)

    else:
        # Default: try saved testset → fall back to built-in questions
        if TESTSET_CSV.exists():
            print(f"  Re-using existing testset: {TESTSET_CSV}")
            df = pd.read_csv(TESTSET_CSV)
            questions, ground_truths = _extract_from_df(df)
        else:
            print("  No testset found — using built-in sample questions.")
            questions = _DEFAULT_QUESTIONS

    if not questions:
        sys.exit("ERROR: No questions to evaluate.")

    print(f"\n  Questions : {len(questions)}")
    print(f"  Ground truth provided : {'yes' if ground_truths else 'no'}")

    # ── Run ──────────────────────────────────────────────────────────────────
    eval_output = asyncio.run(
        evaluate_medrelate(
            questions=questions,
            ground_truths=ground_truths,
            eval_llm_model=args.eval_model,
            eval_pause=args.eval_pause,
        )
    )

    save_report(eval_output["result"], eval_output["rows"])


if __name__ == "__main__":
    main()
