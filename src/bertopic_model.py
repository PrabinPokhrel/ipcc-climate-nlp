"""
bertopic_model.py
BERTopic topic modelling pipeline on climate adaptation abstracts.

Pipeline:
  1. Sentence embeddings via all-MiniLM-L6-v2 (same model as MSc thesis)
  2. Dimensionality reduction via UMAP
  3. Clustering via HDBSCAN
  4. Topic representation via c-TF-IDF
  5. Temporal topic trend analysis (topics over time)
  6. Topic labelling and IPCC period comparison

This directly extends the MSc thesis BERTopic pipeline
(Pokhrel 2025, Dalarna University) from SDG literature
to IPCC climate adaptation literature.

Reference:
  Grootendorst, M. (2022). BERTopic: Neural topic modeling with
  a class-based TF-IDF procedure. arXiv:2203.05794.
"""

import os
import warnings
import numpy as np
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs", "results")
FIGURES_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Model parameters ──────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # Same as MSc thesis
RANDOM_SEED     = 42

# UMAP parameters
UMAP_N_NEIGHBORS  = 15
UMAP_N_COMPONENTS = 5
UMAP_MIN_DIST     = 0.0
UMAP_METRIC       = "cosine"

# HDBSCAN parameters
HDBSCAN_MIN_CLUSTER    = 15
HDBSCAN_MIN_SAMPLES    = 10
HDBSCAN_CLUSTER_METHOD = "eom"

# c-TF-IDF vocabulary
VECTORIZER_NGRAM    = (1, 2)
VECTORIZER_MIN_DF   = 5
VECTORIZER_STOP     = "english"


def load_data():
    path = os.path.join(PROCESSED_DIR, "climate_abstracts_clean.csv")
    df   = pd.read_csv(path)
    docs = df["document"].tolist()
    print(f"Loaded {len(docs):,} documents")
    print(f"Year range: {df['year'].min()} - {df['year'].max()}")
    return docs, df


def build_topic_model():
    """
    Build BERTopic model with explicit sub-components.
    Mirrors the MSc thesis pipeline for comparability.
    """
    # Embedding model - same as MSc thesis (all-MiniLM-L6-v2)
    print("\n  Loading sentence transformer model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    # UMAP dimensionality reduction
    umap_model = UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        n_components=UMAP_N_COMPONENTS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_SEED
    )

    # HDBSCAN clustering
    hdbscan_model = HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER,
        min_samples=HDBSCAN_MIN_SAMPLES,
        cluster_selection_method=HDBSCAN_CLUSTER_METHOD,
        prediction_data=True
    )

    # c-TF-IDF vectorizer
    vectorizer_model = CountVectorizer(
        ngram_range=VECTORIZER_NGRAM,
        min_df=VECTORIZER_MIN_DF,
        stop_words=VECTORIZER_STOP
    )

    # BERTopic model
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=10,
        verbose=True
    )

    return topic_model


def analyse_topics(topic_model, topics, docs, df):
    """Extract and summarise topic information."""

    topic_info = topic_model.get_topic_info()
    n_topics   = len(topic_info[topic_info["Topic"] != -1])
    n_outliers = topic_info[topic_info["Topic"] == -1]["Count"].values[0] \
                 if -1 in topic_info["Topic"].values else 0

    print(f"\n{'='*60}")
    print(f"TOPIC MODELLING RESULTS")
    print(f"{'='*60}")
    print(f"  Documents    : {len(docs):,}")
    print(f"  Topics found : {n_topics}")
    print(f"  Outliers (-1): {n_outliers} ({n_outliers/len(docs)*100:.1f}%)")

    # Top 15 topics by document count
    print(f"\nTop 15 Topics by Document Count:")
    print(f"{'Topic':>6} {'Count':>6} {'Top Words'}")
    print("-" * 60)
    top_topics = topic_info[topic_info["Topic"] != -1].head(15)
    for _, row in top_topics.iterrows():
        topic_id = row["Topic"]
        count    = row["Count"]
        words    = topic_model.get_topic(topic_id)
        top_words = ", ".join([w for w, _ in words[:5]])
        print(f"  {topic_id:>4}   {count:>5}   {top_words}")

    return topic_info, n_topics


def topics_over_time(topic_model, docs, df):
    """
    Compute topics over time for temporal trend analysis.
    Groups by year and computes topic frequency per year.
    """
    print("\nComputing topics over time...")
    timestamps = df["year"].tolist()

    topics_time = topic_model.topics_over_time(
        docs,
        timestamps,
        nr_bins=25,
        evolution_tuning=True,
        global_tuning=True
    )
    return topics_time


def save_results(topic_model, topics, topic_info, topics_time, df):
    """Save all results to CSV files."""

    # 1. Document-level topic assignments
    df["topic"] = topics
    topic_words = {}
    for tid in topic_info["Topic"].unique():
        if tid != -1:
            words = topic_model.get_topic(tid)
            topic_words[tid] = ", ".join([w for w, _ in words[:5]])
    df["topic_words"] = df["topic"].map(topic_words).fillna("outlier")
    df.to_csv(os.path.join(RESULTS_DIR, "documents_with_topics.csv"), index=False)

    # 2. Topic summary
    topic_info.to_csv(os.path.join(RESULTS_DIR, "topic_info.csv"), index=False)

    # 3. Topics over time
    topics_time.to_csv(os.path.join(RESULTS_DIR, "topics_over_time.csv"), index=False)

    # 4. Topic - IPCC period cross-tabulation
    pivot = pd.crosstab(df["topic"], df["ipcc_period"])
    pivot.to_csv(os.path.join(RESULTS_DIR, "topic_by_ipcc_period.csv"))

    # 5. Topic - subcategory cross-tabulation
    pivot2 = pd.crosstab(df["topic"], df["subcategory"])
    pivot2.to_csv(os.path.join(RESULTS_DIR, "topic_by_subcategory.csv"))

    print(f"\n✓ Results saved to {RESULTS_DIR}")


def main():
    print("=" * 60)
    print("IPCC CLIMATE NLP - BERTOPIC MODELLING")
    print(f"Embedding model : {EMBEDDING_MODEL}")
    print(f"UMAP neighbors  : {UMAP_N_NEIGHBORS}")
    print(f"HDBSCAN min cluster: {HDBSCAN_MIN_CLUSTER}")
    print("=" * 60)

    # Load data
    docs, df = load_data()

    # Build model
    print("\nBuilding BERTopic model...")
    topic_model = build_topic_model()

    # Fit model
    print("\nFitting BERTopic (embedding + UMAP + HDBSCAN + c-TF-IDF)...")
    print("This takes 3-8 minutes on CPU...\n")
    topics, probs = topic_model.fit_transform(docs)

    # Analyse topics
    topic_info, n_topics = analyse_topics(topic_model, topics, docs, df)

    # Topics over time
    topics_time = topics_over_time(topic_model, docs, df)

    # Save results
    df["topic"] = topics
    save_results(topic_model, topics, topic_info, topics_time, df)

    # Save model
    model_path = os.path.join(RESULTS_DIR, "bertopic_model")
    topic_model.save(model_path, serialization="safetensors",
                     save_ctfidf=True, save_embedding_model=EMBEDDING_MODEL)
    print(f"✓ Model saved → {model_path}")

    print(f"\n{'='*60}")
    print(f"✓ BERTOPIC COMPLETE")
    print(f"  Topics found : {n_topics}")
    print(f"  Documents    : {len(docs):,}")
    print(f"\n[NEXT] Run: python src/visualise.py")


if __name__ == "__main__":
    main()