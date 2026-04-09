import os
import time
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_URL = os.getenv("FDA_BASE_URL", "https://api.fda.gov/drug/label.json")
API_KEY = os.getenv("FDA_API_KEY", "")
LIMIT = int(os.getenv("FDA_LIMIT", "10"))
SLEEP_BETWEEN_REQUESTS = float(os.getenv("SLEEP_BETWEEN_REQUESTS", "0.5"))

SCRIPT_DIR = Path(__file__).parent
DISEASES_FILE = SCRIPT_DIR / "data" / "diseases.txt"
OUTPUT_FILE = SCRIPT_DIR / "data" / "drug_raw_data.csv"


def safe_get(data: dict, *keys, default=""):
    """Safely traverse nested dict keys, returning default if any key is missing."""
    current = data
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
    return current if current != "" else default


def safe_list_get(lst, index: int = 0, default=""):
    """Safely get an element from a list by index."""
    if isinstance(lst, list) and len(lst) > index:
        return lst[index]
    return default


def extract_drug_record(result: dict, disease: str) -> dict:
    """Extract and flatten a single FDA drug label result into a flat record."""
    openfda = result.get("openfda", {})

    drug_class_list = openfda.get("pharm_class_epc", [])
    drug_class = "|".join(drug_class_list) if isinstance(drug_class_list, list) else ""

    route_list = openfda.get("route", [])
    route = "|".join(route_list) if isinstance(route_list, list) else ""

    return {
        "drug_id": result.get("set_id", ""),
        "brand_name": safe_list_get(openfda.get("brand_name")),
        "generic_name": safe_list_get(openfda.get("generic_name")),
        "drug_class": drug_class,
        "route": route,
        "target_disease": disease,
        "raw_indications": safe_list_get(result.get("indications_and_usage")),
        "raw_adverse_reactions": safe_list_get(result.get("adverse_reactions")),
        "raw_interactions": safe_list_get(result.get("drug_interactions")),
        "raw_contraindications": safe_list_get(result.get("contraindications")),
        "raw_ingredients": safe_list_get(result.get("active_ingredient")),
    }


def fetch_drugs_for_disease(disease: str) -> list[dict]:
    """Call the openFDA API for a single disease and return a list of drug records."""
    params = {
        "search": f'indications_and_usage:"{disease}"',
        "limit": LIMIT,
    }
    if API_KEY:
        params["api_key"] = API_KEY

    try:
        response = requests.get(BASE_URL, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        results = data.get("results", [])
        records = [extract_drug_record(r, disease) for r in results]
        print(f"  [{disease}] -> fetched {len(records)} records")
        return records
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "N/A"
        if status == 404:
            print(f"  [{disease}] -> no results found (404)")
        else:
            print(f"  [{disease}] -> HTTP error {status}: {e}")
        return []
    except requests.exceptions.RequestException as e:
        print(f"  [{disease}] -> request failed: {e}")
        return []
    except ValueError as e:
        print(f"  [{disease}] -> failed to parse JSON: {e}")
        return []


def load_diseases(filepath: Path) -> list[str]:
    """Read diseases from a text file, one per line, ignoring blank lines."""
    with open(filepath, "r", encoding="utf-8") as f:
        diseases = [line.strip() for line in f if line.strip()]
    return diseases


def main():
    print("=== MedRelate AI — openFDA Data Fetcher ===\n")

    if not DISEASES_FILE.exists():
        raise FileNotFoundError(f"Diseases file not found: {DISEASES_FILE}")

    diseases = load_diseases(DISEASES_FILE)
    print(f"Loaded {len(diseases)} diseases from {DISEASES_FILE}\n")

    all_records: list[dict] = []
    seen_ids: set[str] = set()

    for idx, disease in enumerate(diseases, start=1):
        print(f"[{idx}/{len(diseases)}] Fetching: {disease}")
        records = fetch_drugs_for_disease(disease)

        for record in records:
            drug_id = record.get("drug_id", "")
            if drug_id and drug_id in seen_ids:
                continue
            if drug_id:
                seen_ids.add(drug_id)
            all_records.append(record)

        time.sleep(SLEEP_BETWEEN_REQUESTS)

    if not all_records:
        print("\nNo records collected. Check your network or API key.")
        return

    df = pd.DataFrame(all_records)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print(f"\n=== Done ===")
    print(f"Total unique drug records : {len(df)}")
    print(f"Output saved to           : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
