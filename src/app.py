"""
app.py
Streamlit interactive explorer for IPCC Climate Adaptation NLP analysis.

Features:
  - Topic browser with keyword search
  - Interactive topic frequency chart
  - Topics over time with IPCC period markers
  - Document explorer filtered by topic, year, subcategory
  - IPCC period comparison
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="IPCC Climate Adaptation NLP Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR      = os.path.join(os.path.dirname(__file__), "..")
RESULTS_DIR   = os.path.join(BASE_DIR, "outputs", "results")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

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


# ── Data loading ──────────────────────────────────────────────
@st.cache_data
def load_data():
    docs_df     = pd.read_csv(os.path.join(RESULTS_DIR, "documents_with_topics.csv"))
    topic_info  = pd.read_csv(os.path.join(RESULTS_DIR, "topic_info.csv"))
    topics_time = pd.read_csv(os.path.join(RESULTS_DIR, "topics_over_time.csv"))
    return docs_df, topic_info, topics_time


@st.cache_data
def get_topic_labels(topic_info):
    labels = {}
    for _, row in topic_info[topic_info["Topic"] != -1].iterrows():
        tid  = row["Topic"]
        rep  = row["Representation"]
        try:
            words = eval(rep)[:3]
        except Exception:
            words = [str(rep)]
        labels[tid] = f"T{tid}: {', '.join(words)}"
    return labels


# ── Sidebar ───────────────────────────────────────────────────
def render_sidebar(docs_df, topic_info):
    st.sidebar.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/9/95/"
        "IPCC_logo.svg/320px-IPCC_logo.svg.png",
        width=120
    )
    st.sidebar.title("IPCC Climate NLP")
    st.sidebar.markdown(
        "BERTopic analysis of **4,759** climate adaptation abstracts "
        "(2000-2024). Built by Prabin Pokhrel."
    )
    st.sidebar.markdown("---")

    st.sidebar.subheader("Filters")

    year_min, year_max = int(docs_df["year"].min()), int(docs_df["year"].max())
    year_range = st.sidebar.slider(
        "Year range", year_min, year_max, (year_min, year_max)
    )

    periods = st.sidebar.multiselect(
        "IPCC Period",
        options=PERIOD_ORDER,
        default=PERIOD_ORDER
    )

    subcategories = sorted(docs_df["subcategory"].unique().tolist())
    selected_subcats = st.sidebar.multiselect(
        "Subcategory",
        options=subcategories,
        default=subcategories
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Model:** all-MiniLM-L6-v2, UMAP, HDBSCAN, c-TF-IDF  \n"
        "**Topics:** 63  \n"
        "**Outlier rate:** 24.3%  \n"
        "**Source:** OpenAlex API"
    )

    return year_range, periods, selected_subcats


# ── Overview tab ──────────────────────────────────────────────
def tab_overview(docs_df, topic_info, topics_time, year_range, periods, subcats):
    st.header("Overview")

    # Key metrics
    filtered = docs_df[
        (docs_df["year"] >= year_range[0]) &
        (docs_df["year"] <= year_range[1]) &
        (docs_df["ipcc_period"].isin(periods)) &
        (docs_df["subcategory"].isin(subcats))
    ]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", f"{len(filtered):,}")
    col2.metric("Topics", f"{filtered['topic'].nunique() - (1 if -1 in filtered['topic'].values else 0)}")
    col3.metric("Year Range", f"{year_range[0]} - {year_range[1]}")
    col4.metric("Outliers", f"{(filtered['topic'] == -1).sum():,}")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # Publication volume over time
    with col_a:
        annual = filtered.groupby("year").size().reset_index(name="count")
        fig = px.area(
            annual, x="year", y="count",
            title="Publication Volume Over Time",
            color_discrete_sequence=["#2a9d8f"],
            labels={"year": "Year", "count": "Publications"}
        )
        for year, label in [(2007, "AR4"), (2013, "AR5"), (2021, "AR6")]:
            fig.add_vline(x=year, line_dash="dash", line_color="grey",
                          annotation_text=label, annotation_position="top")
        fig.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # IPCC period distribution
    with col_b:
        period_counts = filtered["ipcc_period"].value_counts()
        period_counts = period_counts.reindex(
            [p for p in PERIOD_ORDER if p in period_counts.index]
        )
        fig2 = px.bar(
            x=period_counts.index,
            y=period_counts.values,
            title="Documents by IPCC Period",
            color=period_counts.index,
            color_discrete_map=PERIOD_COLORS,
            labels={"x": "IPCC Period", "y": "Documents"}
        )
        fig2.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Subcategory breakdown
    subcat_counts = filtered["subcategory"].value_counts().reset_index()
    subcat_counts.columns = ["subcategory", "count"]
    fig3 = px.bar(
        subcat_counts, x="count", y="subcategory",
        orientation="h",
        title="Documents by Research Subcategory",
        color="count",
        color_continuous_scale="Teal",
        labels={"count": "Documents", "subcategory": ""}
    )
    fig3.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig3, use_container_width=True)


# ── Topics tab ────────────────────────────────────────────────
def tab_topics(docs_df, topic_info, year_range, periods, subcats):
    st.header("Topic Explorer")

    filtered = docs_df[
        (docs_df["year"] >= year_range[0]) &
        (docs_df["year"] <= year_range[1]) &
        (docs_df["ipcc_period"].isin(periods)) &
        (docs_df["subcategory"].isin(subcats)) &
        (docs_df["topic"] != -1)
    ]

    topic_labels = get_topic_labels(topic_info)

    # Top topics bar chart
    topic_counts = filtered["topic"].value_counts().head(25).reset_index()
    topic_counts.columns = ["topic", "count"]
    topic_counts["label"] = topic_counts["topic"].map(topic_labels)

    fig = px.bar(
        topic_counts, x="count", y="label",
        orientation="h",
        title="Top 25 Topics by Document Count (filtered)",
        color="count",
        color_continuous_scale="RdYlGn",
        labels={"count": "Documents", "label": "Topic"}
    )
    fig.update_layout(height=600, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    # Topic keyword search
    st.subheader("Search Topics by Keyword")
    search = st.text_input("Enter keyword (e.g. drought, coastal, urban):", "")
    if search:
        matched = topic_info[
            topic_info["Representation"].str.contains(search, case=False, na=False)
        ]
        if len(matched) > 0:
            st.write(f"Found {len(matched)} topics matching '{search}':")
            for _, row in matched.iterrows():
                tid  = row["Topic"]
                if tid == -1:
                    continue
                rep  = row["Representation"]
                cnt  = row["Count"]
                try:
                    words = ", ".join(eval(rep)[:8])
                except Exception:
                    words = str(rep)
                st.markdown(f"**T{tid}** ({cnt} docs): {words}")
        else:
            st.info(f"No topics found matching '{search}'")


# ── Trends tab ────────────────────────────────────────────────
def tab_trends(docs_df, topic_info, topics_time, year_range, periods, subcats):
    st.header("Topic Trends Over Time")

    topic_labels = get_topic_labels(topic_info)
    top_topics   = topic_info[topic_info["Topic"] != -1].head(20)["Topic"].tolist()

    selected_topics = st.multiselect(
        "Select topics to display:",
        options=top_topics,
        default=top_topics[:6],
        format_func=lambda x: topic_labels.get(x, f"T{x}")
    )

    if not selected_topics:
        st.info("Select at least one topic above.")
        return

    tdf = topics_time[
        (topics_time["Topic"].isin(selected_topics)) &
        (topics_time["Timestamp"] >= year_range[0]) &
        (topics_time["Timestamp"] <= year_range[1])
    ].copy()
    tdf["label"] = tdf["Topic"].map(topic_labels)

    fig = px.line(
        tdf, x="Timestamp", y="Frequency",
        color="label",
        title="Topic Frequency Over Time",
        labels={"Timestamp": "Year", "Frequency": "Documents per Year", "label": "Topic"},
        markers=True
    )

    for year, label, color in [
        (2007, "AR4 (2007)", "#457b9d"),
        (2013, "AR5 (2013)", "#2a9d8f"),
        (2021, "AR6 (2021)", "#e63946"),
    ]:
        fig.add_vline(
            x=year, line_dash="dash",
            line_color=color, opacity=0.6,
            annotation_text=label,
            annotation_position="top"
        )

    fig.update_layout(height=500, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True)

    # IPCC period comparison for selected topics
    st.subheader("IPCC Period Breakdown for Selected Topics")
    sel_df = docs_df[
        (docs_df["topic"].isin(selected_topics)) &
        (docs_df["ipcc_period"].isin(periods))
    ]
    pivot = pd.crosstab(
        sel_df["topic"].map(topic_labels),
        sel_df["ipcc_period"]
    )
    avail_periods = [p for p in PERIOD_ORDER if p in pivot.columns]
    pivot = pivot[avail_periods]
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig2 = px.imshow(
        pivot_pct.round(1),
        color_continuous_scale="RdYlGn",
        title="Topic Share by IPCC Period (% row-normalised)",
        text_auto=".0f",
        labels={"color": "%"}
    )
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)


# ── Documents tab ─────────────────────────────────────────────
def tab_documents(docs_df, topic_info, year_range, periods, subcats):
    st.header("Document Explorer")

    topic_labels = get_topic_labels(topic_info)

    col1, col2 = st.columns(2)
    with col1:
        topic_options = [-1] + topic_info[topic_info["Topic"] != -1]["Topic"].tolist()[:30]
        selected_topic = st.selectbox(
            "Filter by topic:",
            options=topic_options,
            format_func=lambda x: "All topics" if x == -1 else topic_labels.get(x, f"T{x}")
        )
    with col2:
        keyword = st.text_input("Search in title/abstract:", "")

    filtered = docs_df[
        (docs_df["year"] >= year_range[0]) &
        (docs_df["year"] <= year_range[1]) &
        (docs_df["ipcc_period"].isin(periods)) &
        (docs_df["subcategory"].isin(subcats))
    ].copy()

    if selected_topic != -1:
        filtered = filtered[filtered["topic"] == selected_topic]

    if keyword:
        mask = (
            filtered["title"].str.contains(keyword, case=False, na=False) |
            filtered["abstract"].str.contains(keyword, case=False, na=False)
        )
        filtered = filtered[mask]

    filtered["topic_label"] = filtered["topic"].map(topic_labels).fillna("Outlier")

    st.write(f"Showing {len(filtered):,} documents")

    display_cols = ["year", "title", "topic_label", "ipcc_period", "subcategory", "cited_by"]
    display = filtered[display_cols].head(100).copy()
    display.columns = ["Year", "Title", "Topic", "IPCC Period", "Subcategory", "Citations"]
    display["Title"] = display["Title"].str[:120] + "..."

    st.dataframe(display, use_container_width=True, height=500)


# ── Main app ──────────────────────────────────────────────────
def main():
    st.title("🌍 IPCC Climate Adaptation NLP Explorer")
    st.markdown(
        "Interactive explorer for BERTopic analysis of **4,759 climate adaptation abstracts** "
        "(OpenAlex, 2000-2024). Built by **Prabin Pokhrel** as part of a PhD application portfolio."
    )

    try:
        docs_df, topic_info, topics_time = load_data()
    except FileNotFoundError:
        st.error(
            "Results not found. Please run the full pipeline first:\n\n"
            "```\npython src/fetch_data.py\n"
            "python src/preprocess.py\n"
            "python src/bertopic_model.py\n```"
        )
        return

    year_range, periods, subcats = render_sidebar(docs_df, topic_info)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview", "Topics", "Trends", "Documents"
    ])

    with tab1:
        tab_overview(docs_df, topic_info, topics_time, year_range, periods, subcats)
    with tab2:
        tab_topics(docs_df, topic_info, year_range, periods, subcats)
    with tab3:
        tab_trends(docs_df, topic_info, topics_time, year_range, periods, subcats)
    with tab4:
        tab_documents(docs_df, topic_info, year_range, periods, subcats)


if __name__ == "__main__":
    main()