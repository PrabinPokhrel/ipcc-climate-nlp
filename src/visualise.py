"""
visualise.py
Produces publication-quality figures for IPCC Climate NLP analysis.

Fig 1 - Topic frequency bar chart (top 20 topics)
Fig 2 - Topics over time (temporal trend lines)
Fig 3 - IPCC period comparison heatmap
Fig 4 - Publication volume trend by subcategory
Fig 5 - Topic similarity matrix
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs", "results")
FIGURES_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 130

# Colour palette for IPCC periods
PERIOD_COLORS = {
    "Pre-AR4 (before 2007)":       "#8ecae6",
    "AR4 period (2007-2013)":      "#457b9d",
    "AR5/AR6 period (2014-2021)":  "#2a9d8f",
    "Post-AR6 (2022-2024)":        "#e63946",
}

PERIOD_ORDER = [
    "Pre-AR4 (before 2007)",
    "AR4 period (2007-2013)",
    "AR5/AR6 period (2014-2021)",
    "Post-AR6 (2022-2024)",
]

SUBCATEGORY_COLORS = {
    "Flood and Water Risk":        "#457b9d",
    "Drought and Dryness":         "#e9c46a",
    "Sea Level and Coastal":       "#2a9d8f",
    "Heat and Urban":              "#e63946",
    "Agriculture and Food":        "#f4a261",
    "Ecosystem and Biodiversity":  "#52b788",
    "Policy and Governance":       "#6d6875",
    "Health and Society":          "#b5838d",
    "General Adaptation":          "#adb5bd",
}


def load_data():
    docs_df      = pd.read_csv(os.path.join(RESULTS_DIR, "documents_with_topics.csv"))
    topic_info   = pd.read_csv(os.path.join(RESULTS_DIR, "topic_info.csv"))
    topics_time  = pd.read_csv(os.path.join(RESULTS_DIR, "topics_over_time.csv"))
    period_pivot = pd.read_csv(os.path.join(RESULTS_DIR, "topic_by_ipcc_period.csv"), index_col=0)
    return docs_df, topic_info, topics_time, period_pivot


# ── Fig 1: Topic frequency bar chart ─────────────────────────
def fig1_topic_frequency(topic_info):
    # Top 20 topics excluding outliers
    top = topic_info[topic_info["Topic"] != -1].head(20).copy()

    # Shorten topic representation for labels
    top["short_label"] = top["Representation"].apply(
        lambda x: ", ".join(eval(x)[:3]) if isinstance(x, str) else str(x)
    )

    fig, ax = plt.subplots(figsize=(13, 8))
    colors  = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top)))

    bars = ax.barh(
        range(len(top)), top["Count"].values,
        color=colors, edgecolor="white", height=0.75
    )

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(
        [f"T{row['Topic']}: {row['short_label']}"
         for _, row in top.iterrows()],
        fontsize=9
    )
    ax.invert_yaxis()

    for bar, val in zip(bars, top["Count"].values):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
                f"{val}", va="center", fontsize=8)

    ax.set_xlabel("Number of Documents", fontsize=12)
    ax.set_title(
        "Top 20 BERTopic Topics - Climate Adaptation Literature (2000-2024)\n"
        "all-MiniLM-L6-v2 embeddings, UMAP, HDBSCAN, c-TF-IDF | 4,759 abstracts, 63 topics",
        fontsize=11, fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig1_topic_frequency.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Fig 1 saved → {out}")


# ── Fig 2: Topics over time ───────────────────────────────────
def fig2_topics_over_time(topics_time, topic_info):
    # Select top 8 topics for clarity
    top_topics = topic_info[topic_info["Topic"] != -1].head(8)["Topic"].tolist()

    # Topic labels
    topic_labels = {}
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        tid   = row["Topic"]
        rep   = row["Representation"]
        words = eval(rep)[:2] if isinstance(rep, str) else []
        topic_labels[tid] = f"T{tid}: {', '.join(words)}"

    fig, ax = plt.subplots(figsize=(14, 7))
    colors  = plt.cm.tab10(np.linspace(0, 1, len(top_topics)))

    for tid, color in zip(top_topics, colors):
        tdf = topics_time[topics_time["Topic"] == tid].copy()
        if len(tdf) < 3:
            continue
        tdf = tdf.sort_values("Timestamp")
        ax.plot(
            tdf["Timestamp"], tdf["Frequency"],
            lw=2.5, color=color, marker="o", markersize=4,
            label=topic_labels.get(tid, f"T{tid}"), alpha=0.85
        )

    # IPCC report release lines
    for year, label, color in [
        (2007, "AR4 (2007)", "#457b9d"),
        (2013, "AR5 (2013)", "#2a9d8f"),
        (2021, "AR6 (2021)", "#e63946"),
    ]:
        ax.axvline(year, color=color, lw=1.5, linestyle="--", alpha=0.7)
        ax.text(year + 0.2, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 30,
                label, fontsize=8, color=color, rotation=90, va="top")

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Topic Frequency (documents per year)", fontsize=12)
    ax.set_title(
        "Climate Adaptation Topic Trends Over Time (2000-2024)\n"
        "Top 8 topics by document count, with IPCC report release markers",
        fontsize=11, fontweight="bold"
    )
    ax.legend(loc="upper left", fontsize=8, ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig2_topics_over_time.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Fig 2 saved → {out}")


# ── Fig 3: IPCC period comparison heatmap ────────────────────
def fig3_ipcc_period_heatmap(docs_df, topic_info):
    # Top 15 topics
    top_topics = topic_info[topic_info["Topic"] != -1].head(15)["Topic"].tolist()
    df_top     = docs_df[docs_df["topic"].isin(top_topics)].copy()

    # Topic labels
    topic_labels = {}
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        tid   = row["Topic"]
        rep   = row["Representation"]
        words = eval(rep)[:2] if isinstance(rep, str) else []
        topic_labels[tid] = f"T{tid}: {', '.join(words)}"

    pivot = pd.crosstab(
        df_top["topic"].map(topic_labels),
        df_top["ipcc_period"]
    )[PERIOD_ORDER]

    # Normalise by row (topic) to show proportional shift
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Panel A: Raw counts
    sns.heatmap(
        pivot, ax=axes[0], cmap="YlOrRd",
        annot=True, fmt="d", linewidths=0.5,
        annot_kws={"size": 8}, cbar_kws={"shrink": 0.8}
    )
    axes[0].set_title("Raw Document Counts by Topic and IPCC Period",
                      fontsize=10, fontweight="bold")
    axes[0].set_xlabel("IPCC Period", fontsize=10)
    axes[0].set_ylabel("Topic", fontsize=10)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].tick_params(axis="y", labelsize=8)

    # Panel B: Row-normalised proportions
    sns.heatmap(
        pivot_norm, ax=axes[1], cmap="RdYlGn",
        annot=True, fmt=".0f", linewidths=0.5,
        annot_kws={"size": 8}, cbar_kws={"shrink": 0.8, "label": "%"}
    )
    axes[1].set_title("Topic Share by IPCC Period (%)\n"
                      "Row-normalised - shows how each topic shifted across report cycles",
                      fontsize=10, fontweight="bold")
    axes[1].set_xlabel("IPCC Period", fontsize=10)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].tick_params(axis="y", labelsize=8)

    plt.suptitle(
        "Topic Distribution Across IPCC Report Periods\n"
        "Climate Adaptation Literature 2000-2024 | BERTopic | 4,759 Abstracts",
        fontsize=12, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig3_ipcc_period_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Fig 3 saved → {out}")


# ── Fig 4: Publication volume trend ──────────────────────────
def fig4_publication_trend(docs_df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: Overall trend with IPCC period shading
    annual = docs_df.groupby("year").size().reset_index(name="count")

    ax = axes[0]
    ax.fill_between(annual["year"], annual["count"],
                    alpha=0.3, color="#2a9d8f")
    ax.plot(annual["year"], annual["count"],
            color="#2a9d8f", lw=2.5, marker="o", markersize=5)

    # IPCC period shading
    ax.axvspan(2000, 2007, alpha=0.05, color="#8ecae6", label="Pre-AR4")
    ax.axvspan(2007, 2013, alpha=0.08, color="#457b9d", label="AR4 period")
    ax.axvspan(2013, 2021, alpha=0.08, color="#2a9d8f", label="AR5/AR6 period")
    ax.axvspan(2021, 2024, alpha=0.08, color="#e63946", label="Post-AR6")

    for year, label in [(2007, "AR4"), (2013, "AR5"), (2021, "AR6")]:
        ax.axvline(year, color="grey", lw=1.2, linestyle="--")
        ax.text(year + 0.1, annual["count"].max() * 0.95,
                label, fontsize=8, color="grey")

    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Number of Publications", fontsize=12)
    ax.set_title("Climate Adaptation Publication Volume (2000-2024)\n"
                 "Shaded regions correspond to IPCC report cycles",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel B: Stacked area by subcategory
    ax2 = axes[1]
    subcat_annual = docs_df.groupby(["year", "subcategory"]).size().unstack(fill_value=0)

    subcats = [s for s in SUBCATEGORY_COLORS.keys() if s in subcat_annual.columns]
    colors  = [SUBCATEGORY_COLORS[s] for s in subcats]

    ax2.stackplot(
        subcat_annual.index,
        [subcat_annual[s] for s in subcats],
        labels=subcats,
        colors=colors,
        alpha=0.85
    )

    ax2.set_xlabel("Year", fontsize=12)
    ax2.set_ylabel("Number of Publications", fontsize=12)
    ax2.set_title("Publication Volume by Subcategory (2000-2024)\n"
                  "Stacked area chart - shows growth of each research stream",
                  fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7, ncol=1, framealpha=0.9)
    ax2.grid(True, alpha=0.2)

    plt.suptitle("Climate Adaptation Research Volume Trends\n"
                 "OpenAlex Database | 4,759 Abstracts | 2000-2024",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig4_publication_trend.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Fig 4 saved → {out}")


# ── Fig 5: Topic word importance (top topics) ─────────────────
def fig5_topic_words(topic_info):
    """
    Bar charts showing top words for the 6 largest topics.
    Shows c-TF-IDF word importance scores.
    """
    from bertopic import BERTopic as BT

    # Load saved model
    model_path  = os.path.join(RESULTS_DIR, "bertopic_model")
    try:
        topic_model = BT.load(model_path)
    except Exception as e:
        print(f"  Could not load model for Fig 5: {e}")
        print("  Skipping Fig 5...")
        return

    top_topics = topic_info[topic_info["Topic"] != -1].head(6)["Topic"].tolist()

    topic_labels = {}
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        tid   = row["Topic"]
        rep   = row["Representation"]
        words = eval(rep)[:3] if isinstance(rep, str) else []
        topic_labels[tid] = f"T{tid}: {', '.join(words)}"

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, 6))

    for i, (tid, color) in enumerate(zip(top_topics, colors)):
        words_scores = topic_model.get_topic(tid)
        if not words_scores:
            continue

        words  = [w for w, _ in words_scores[:10]]
        scores = [s for _, s in words_scores[:10]]

        ax = axes[i]
        ax.barh(range(len(words)), scores, color=color, alpha=0.8, edgecolor="white")
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(topic_labels.get(tid, f"T{tid}"), fontsize=10, fontweight="bold")
        ax.set_xlabel("c-TF-IDF Score", fontsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle(
        "Top 10 Words per Topic (c-TF-IDF Importance Scores)\n"
        "Six Largest Topics - Climate Adaptation BERTopic Model",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "fig5_topic_words.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Fig 5 saved → {out}")


# ── Main ──────────────────────────────────────────────────────
def main():
    print("Generating figures...\n")
    docs_df, topic_info, topics_time, period_pivot = load_data()

    fig1_topic_frequency(topic_info)
    fig2_topics_over_time(topics_time, topic_info)
    fig3_ipcc_period_heatmap(docs_df, topic_info)
    fig4_publication_trend(docs_df)
    fig5_topic_words(topic_info)

    print(f"\n✓ ALL FIGURES SAVED → {FIGURES_DIR}")
    print(f"  fig1_topic_frequency.png    - Top 20 topics by document count")
    print(f"  fig2_topics_over_time.png   - Topic trends with IPCC markers")
    print(f"  fig3_ipcc_period_heatmap.png - Topic distribution across report cycles")
    print(f"  fig4_publication_trend.png  - Volume trends by year and subcategory")
    print(f"  fig5_topic_words.png        - c-TF-IDF word scores for top topics")


if __name__ == "__main__":
    main()