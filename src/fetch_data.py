"""
fetch_data.py
Downloads climate adaptation research abstracts from OpenAlex API.
OpenAlex is a free, open academic database - no API key required.
https://openalex.org/

Target: IPCC AR4/AR5/AR6 related climate adaptation literature
Coverage: 2000-2024, ~3000-5000 abstracts
Fields: title, abstract, year, cited_by_count, doi

This directly extends the MSc thesis BERTopic pipeline
(Pokhrel 2025, Dalarna University) from SDG topic modelling
to climate adaptation trend analysis, targeting the ETH Zurich
DEPOPLAND position (Dr. Maarten van Strien).
"""

import os
import time
import json
import requests
import pandas as pd
from tqdm import tqdm

# ── Output path ───────────────────────────────────────────────
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

# ── OpenAlex API parameters ───────────────────────────────────
BASE_URL   = "https://api.openalex.org/works"
EMAIL      = "prabinpokhrel261@gmail.com"   # Polite pool access

# Search queries covering IPCC AR4/AR5/AR6 themes
SEARCH_QUERIES = [
    "climate adaptation",
    "climate change adaptation",
    "climate resilience",
    "climate vulnerability",
    "climate risk assessment",
    "extreme weather adaptation",
    "flood risk adaptation",
    "drought adaptation",
    "sea level rise adaptation",
    "climate change mitigation adaptation",
]

START_YEAR    = 2000
END_YEAR      = 2024
PER_PAGE      = 200    # Maximum allowed by OpenAlex
MAX_PER_QUERY = 500    # Cap per query to keep dataset manageable


def fetch_abstracts(query, start_year, end_year, max_results=500):
    """
    Fetch abstracts from OpenAlex API for a given query and year range.
    Uses cursor-based pagination for reliable retrieval.
    """
    records = []
    cursor  = "*"
    fetched = 0

    params = {
        "search":    query,
        "filter":    f"publication_year:{start_year}-{end_year},has_abstract:true",
        "per-page":  PER_PAGE,
        "select":    "id,title,abstract_inverted_index,publication_year,cited_by_count,doi,concepts",
        "mailto":    EMAIL,
    }

    while fetched < max_results:
        params["cursor"] = cursor
        try:
            r = requests.get(BASE_URL, params=params, timeout=30)
            if r.status_code != 200:
                print(f"    HTTP {r.status_code} for query '{query}' — stopping")
                break

            data  = r.json()
            works = data.get("results", [])
            if not works:
                break

            for work in works:
                # Reconstruct abstract from inverted index
                inv_idx = work.get("abstract_inverted_index")
                if not inv_idx:
                    continue

                # Reconstruct: {word: [positions]} -> ordered words
                word_positions = []
                for word, positions in inv_idx.items():
                    for pos in positions:
                        word_positions.append((pos, word))
                word_positions.sort()
                abstract = " ".join(w for _, w in word_positions)

                if len(abstract.split()) < 30:
                    continue   # Skip very short abstracts

                records.append({
                    "id":           work.get("id", ""),
                    "title":        work.get("title", ""),
                    "abstract":     abstract,
                    "year":         work.get("publication_year"),
                    "cited_by":     work.get("cited_by_count", 0),
                    "doi":          work.get("doi", ""),
                    "query":        query,
                })

            fetched += len(works)

            # Get next cursor
            meta   = data.get("meta", {})
            cursor = meta.get("next_cursor")
            if not cursor or len(works) < PER_PAGE:
                break

            time.sleep(0.1)   # Polite rate limiting

        except Exception as e:
            print(f"    Error: {e}")
            break

    return records


def main():
    print("=" * 60)
    print("IPCC CLIMATE NLP - DATA COLLECTION")
    print("Source: OpenAlex API (open, no key required)")
    print(f"Period: {START_YEAR}-{END_YEAR}")
    print(f"Queries: {len(SEARCH_QUERIES)}")
    print("=" * 60 + "\n")

    all_records = []

    for query in tqdm(SEARCH_QUERIES, desc="Queries"):
        print(f"\n  Fetching: '{query}'...")
        records = fetch_abstracts(query, START_YEAR, END_YEAR, MAX_PER_QUERY)
        all_records.extend(records)
        print(f"    Retrieved: {len(records)} abstracts")
        time.sleep(0.5)   # Pause between queries

    # Combine and deduplicate by OpenAlex ID
    df = pd.DataFrame(all_records)
    print(f"\nTotal before dedup : {len(df):,}")

    df = df.drop_duplicates(subset="id")
    print(f"Total after dedup  : {len(df):,}")

    # Filter to English abstracts with reasonable length
    df = df[df["abstract"].str.split().str.len() >= 50]
    df = df[df["year"].notna()]
    df["year"] = df["year"].astype(int)

    print(f"After quality filter: {len(df):,}")
    print(f"\nYear distribution:")
    print(df.groupby("year").size().to_string())

    out_path = os.path.join(RAW_DIR, "climate_abstracts_raw.csv")
    df.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"✓ DOWNLOAD COMPLETE")
    print(f"  Records   : {len(df):,}")
    print(f"  Output    : {out_path}")
    print(f"  Columns   : {list(df.columns)}")
    print(f"\n[NEXT] Run: python src/preprocess.py")


if __name__ == "__main__":
    main()