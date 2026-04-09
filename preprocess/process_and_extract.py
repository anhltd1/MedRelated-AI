import os
import json
import time
import pandas as pd
from pathlib import Path
from openai import OpenAI, APIError, RateLimitError
from dotenv import load_dotenv

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
INPUT_FILE = SCRIPT_DIR / "data" / "drug_raw_data.csv"
OUTPUT_FILE = SCRIPT_DIR / "data" / "drug_processed_data.json"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "") or None
LLM_BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE", "5"))
LLM_BATCH_SLEEP = float(os.getenv("LLM_BATCH_SLEEP", "1.0"))

# Gemini uses OpenAI-compatible endpoint
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Truncate long raw text fields to stay within token budget
MAX_FIELD_CHARS = 2000

# ── LLM prompt ─────────────────────────────────────────────────────────────
EXTRACTION_PROMPT = """\
You are a pharmaceutical data extraction expert.

Given the drug label text below, extract the requested information and return ONLY \
a valid JSON object — no markdown fences, no explanation, nothing else.

=== Drug Label Fields ===
INDICATIONS AND USAGE:
{raw_indications}

ADVERSE REACTIONS:
{raw_adverse_reactions}

DRUG INTERACTIONS:
{raw_interactions}

CONTRAINDICATIONS:
{raw_contraindications}
=========================

Return a JSON object with exactly these four keys:

{{
  "clean_indications": "<2-4 sentence plain-English summary of what conditions this drug treats>",
  "clean_contraindications": "<2-4 sentence plain-English summary of when this drug must NOT be used>",
  "side_effects": ["<symptom 1>", "<symptom 2>", ...],
  "interacting_drugs": ["<drug name 1>", "<drug name 2>", ...]
}}

Rules:
- "side_effects": specific symptom names only (e.g. "headache", "nausea"). 10-15 items max.
- "interacting_drugs": generic drug names only. 10-15 items max.
- If a section has no data, return "" or [].
- ONLY output the JSON object.\
"""


# ── Client factory ──────────────────────────────────────────────────────────
def build_llm_client() -> OpenAI:
    if LLM_PROVIDER == "gemini":
        return OpenAI(api_key=LLM_API_KEY, base_url=GEMINI_BASE_URL)
    base_url = LLM_BASE_URL
    return OpenAI(api_key=LLM_API_KEY, base_url=base_url)


# ── Extraction helpers ──────────────────────────────────────────────────────
def _truncate(text: str | None, max_chars: int = MAX_FIELD_CHARS) -> str:
    if not text:
        return ""
    return str(text)[:max_chars]


def _parse_llm_response(content: str) -> dict:
    """Strip markdown code fences if present, then parse JSON."""
    content = content.strip()
    if content.startswith("```"):
        # Remove opening fence (```json or ```)
        lines = content.splitlines()
        lines = lines[1:]
        # Remove closing fence
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    return json.loads(content)


_EMPTY_EXTRACTION: dict = {
    "clean_indications": "",
    "clean_contraindications": "",
    "side_effects": [],
    "interacting_drugs": [],
}


def extract_with_llm(client: OpenAI, row: dict, retries: int = 2) -> dict:
    """Call the LLM and return structured extraction. Falls back to empty on failure."""
    prompt = EXTRACTION_PROMPT.format(
        raw_indications=_truncate(row.get("raw_indications")),
        raw_adverse_reactions=_truncate(row.get("raw_adverse_reactions")),
        raw_interactions=_truncate(row.get("raw_interactions")),
        raw_contraindications=_truncate(row.get("raw_contraindications"), 1000),
    )

    kwargs: dict = dict(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024,
    )

    # JSON mode is supported by OpenAI; skip for Gemini to avoid errors
    if LLM_PROVIDER == "openai":
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(1, retries + 2):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            result = _parse_llm_response(content)

            # Normalise: ensure lists are actually lists
            for key in ("side_effects", "interacting_drugs"):
                if not isinstance(result.get(key), list):
                    result[key] = []

            return result

        except RateLimitError:
            wait = 10 * attempt
            print(f"    Rate limit hit — waiting {wait}s before retry {attempt}…")
            time.sleep(wait)

        except APIError as e:
            print(f"    API error (attempt {attempt}): {e}")
            if attempt > retries:
                break
            time.sleep(3)

        except json.JSONDecodeError as e:
            print(f"    JSON parse error (attempt {attempt}): {e}")
            if attempt > retries:
                break

        except Exception as e:
            print(f"    Unexpected error (attempt {attempt}): {e}")
            break

    return dict(_EMPTY_EXTRACTION)


# ── Checkpoint helpers ──────────────────────────────────────────────────────
def load_checkpoint(output_file: Path) -> dict[str, dict]:
    """Return already-processed records keyed by drug_id."""
    if not output_file.exists():
        return {}
    try:
        with open(output_file, "r", encoding="utf-8") as f:
            records: list[dict] = json.load(f)
        return {r["drug_id"]: r for r in records if r.get("drug_id")}
    except (json.JSONDecodeError, KeyError):
        return {}


def save_checkpoint(records: list[dict], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


# ── Main ────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=== MedRelate AI — LLM Data Processor (Step 2) ===\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    if not LLM_API_KEY:
        raise ValueError("LLM_API_KEY is not set in .env")

    # ── Load raw data ──────────────────────────────────────────────────────
    df = pd.read_csv(INPUT_FILE, dtype=str).fillna("")
    print(f"Loaded {len(df)} raw rows from {INPUT_FILE}")

    # ── Filter: drop rows with missing brand_name or generic_name ──────────
    def is_blank(s: str) -> bool:
        return not s.strip() or s.strip().lower() == "unknown"

    mask_invalid = df["brand_name"].apply(is_blank) | df["generic_name"].apply(is_blank)
    df_clean = df[~mask_invalid].reset_index(drop=True)
    print(f"Filtered: dropped {mask_invalid.sum()} rows with missing brand/generic name")
    print(f"Remaining to process: {len(df_clean)} rows\n")

    # ── Load checkpoint ────────────────────────────────────────────────────
    checkpoint = load_checkpoint(OUTPUT_FILE)
    print(f"Checkpoint: {len(checkpoint)} records already done\n")

    client = build_llm_client()
    results: list[dict] = list(checkpoint.values())
    new_count = 0

    # ── Process each row ───────────────────────────────────────────────────
    total = len(df_clean)
    for idx, row in df_clean.iterrows():
        drug_id = str(row.get("drug_id", "")).strip()
        brand_name = str(row.get("brand_name", "")).strip()
        pos = idx + 1  # 1-based display index

        if drug_id in checkpoint:
            continue

        print(f"[{pos}/{total}] {brand_name} ({drug_id[:8]}…)")
        extracted = extract_with_llm(client, row.to_dict())

        record: dict = {
            # ── Passthrough fields ──
            "drug_id": drug_id,
            "brand_name": brand_name,
            "generic_name": str(row.get("generic_name", "")).strip(),
            "drug_class": str(row.get("drug_class", "")).strip(),
            "route": str(row.get("route", "")).strip(),
            "target_disease": str(row.get("target_disease", "")).strip(),
            "raw_ingredients": str(row.get("raw_ingredients", "")).strip(),
            # ── Raw text (kept for reference) ──
            "raw_indications": str(row.get("raw_indications", "")),
            "raw_adverse_reactions": str(row.get("raw_adverse_reactions", "")),
            "raw_interactions": str(row.get("raw_interactions", "")),
            "raw_contraindications": str(row.get("raw_contraindications", "")),
            # ── LLM-extracted fields ──
            "clean_indications": extracted["clean_indications"],
            "clean_contraindications": extracted["clean_contraindications"],
            "side_effects": extracted["side_effects"],
            "interacting_drugs": extracted["interacting_drugs"],
        }

        results.append(record)
        checkpoint[drug_id] = record
        new_count += 1

        # Save checkpoint every BATCH_SIZE records
        if new_count % LLM_BATCH_SIZE == 0:
            save_checkpoint(results, OUTPUT_FILE)
            print(f"  [Checkpoint] Saved {len(results)} records")

        time.sleep(LLM_BATCH_SLEEP)

    # ── Final save ─────────────────────────────────────────────────────────
    save_checkpoint(results, OUTPUT_FILE)
    print(f"\n=== Done ===")
    print(f"Total records in output : {len(results)}")
    print(f"Newly processed         : {new_count}")
    print(f"Output saved to         : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
