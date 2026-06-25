"""
preprocess.py
Cleans and prepares climate adaptation abstracts for BERTopic modelling.

Steps:
  1. Text cleaning - remove special characters, normalise whitespace
  2. Combine title and abstract into single document
  3. Remove duplicates and near-duplicates
  4. Assign IPCC report period labels (AR4, AR5, AR6)
  5. Save processed corpus ready for BERTopic
"""

import os
import re
import pandas as pd
import numpy as np

RAW_PATH      = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "climate_abstracts_raw.csv")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# IPCC report period labels
def assign_ipcc_period(year):
    if year < 2007:
        return "Pre-AR4 (before 2007)"
    elif year <= 2013:
        return "AR4 period (2007-2013)"
    elif year <= 2021:
        return "AR5/AR6 period (2014-2021)"
    else:
        return "Post-AR6 (2022-2024)"

# Climate adaptation subcategory keywords
SUBCATEGORIES = {
    "Flood and Water Risk":      ["flood", "inundation", "river", "precipitation", "rainfall", "runoff", "watershed"],
    "Drought and Dryness":       ["drought", "dryness", "arid", "water stress", "desertification", "soil moisture"],
    "Sea Level and Coastal":     ["sea level", "coastal", "storm surge", "erosion", "shoreline", "marine"],
    "Heat and Urban":            ["heat", "urban heat", "temperature", "heatwave", "thermal", "cooling"],
    "Agriculture and Food":      ["agriculture", "crop", "food security", "farming", "irrigation", "yield"],
    "Ecosystem and Biodiversity":["ecosystem", "biodiversity", "species", "habitat", "forest", "wetland"],
    "Policy and Governance":     ["policy", "governance", "framework", "institution", "stakeholder", "planning"],
    "Health and Society":        ["health", "disease", "mortality", "vulnerability", "community", "livelihoods"],
}


def clean_text(text):
    """Clean and normalise text for NLP processing."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove special characters but keep sentence structure
    text = re.sub(r"[^\w\s\.\,\;\:\-\(\)]", " ", text)
    # Normalise whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Remove very short tokens
    text = " ".join(w for w in text.split() if len(w) > 1)
    return text


def assign_subcategory(text):
    """Assign primary subcategory based on keyword matching."""
    text_lower = text.lower()
    scores = {}
    for cat, keywords in SUBCATEGORIES.items():
        scores[cat] = sum(1 for kw in keywords if kw in text_lower)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General Adaptation"


def main():
    print("=" * 60)
    print("IPCC CLIMATE NLP - PREPROCESSING")
    print("=" * 60)

    df = pd.read_csv(RAW_PATH)
    print(f"\nLoaded {len(df):,} raw abstracts")

    # 1. Combine title and abstract
    df["title"]    = df["title"].fillna("").apply(clean_text)
    df["abstract"] = df["abstract"].fillna("").apply(clean_text)
    df["document"] = df["title"] + ". " + df["abstract"]
    df["document"] = df["document"].apply(clean_text)

    # 2. Filter by document length
    df["word_count"] = df["document"].str.split().str.len()
    before = len(df)
    df = df[df["word_count"] >= 60]
    print(f"After length filter (>=60 words): {len(df):,} (removed {before-len(df)})")

    # 3. Remove exact duplicates on document text
    before = len(df)
    df = df.drop_duplicates(subset="document")
    print(f"After text dedup: {len(df):,} (removed {before-len(df)})")

    # 4. Assign IPCC period labels
    df["ipcc_period"] = df["year"].apply(assign_ipcc_period)

    # 5. Assign subcategory
    df["subcategory"] = df["document"].apply(assign_subcategory)

    # 6. Sort by year
    df = df.sort_values("year").reset_index(drop=True)

    # Print summary
    print(f"\nFinal corpus: {len(df):,} documents")
    print(f"Year range  : {df['year'].min()} - {df['year'].max()}")
    print(f"Word count  : mean={df['word_count'].mean():.0f}, "
          f"min={df['word_count'].min()}, max={df['word_count'].max()}")

    print(f"\nIPCC Period Distribution:")
    print(df["ipcc_period"].value_counts().to_string())

    print(f"\nSubcategory Distribution:")
    print(df["subcategory"].value_counts().to_string())

    # Save
    out_path = os.path.join(PROCESSED_DIR, "climate_abstracts_clean.csv")
    df.to_csv(out_path, index=False)

    # Save document list separately for BERTopic
    docs_path = os.path.join(PROCESSED_DIR, "documents.txt")
    with open(docs_path, "w", encoding="utf-8") as f:
        for doc in df["document"]:
            f.write(doc + "\n")

    print(f"\n✓ Saved {len(df):,} documents → {out_path}")
    print(f"✓ Saved document list → {docs_path}")
    print(f"\n[NEXT] Run: python src/bertopic_model.py")


if __name__ == "__main__":
    main()