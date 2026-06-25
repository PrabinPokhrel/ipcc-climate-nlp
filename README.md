# IPCC Climate Adaptation NLP

**BERTopic Topic Modelling of Climate Adaptation Literature (2000-2024)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![BERTopic](https://img.shields.io/badge/BERTopic-0.17-orange)](https://maartengr.github.io/BERTopic/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen)]()
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B)](https://ipcc-climate-nlp-bwgcksyqzzgqomjqe9mwxv.streamlit.app/)

> **Portfolio project supporting PhD application to the DEPOPLAND group, ETH Zurich (Dr. Maarten van Strien). Extends the MSc thesis BERTopic pipeline (Pokhrel, Dalarna University, 2025) from SDG literature to IPCC climate adaptation literature, applying the same all-MiniLM-L6-v2 / UMAP / HDBSCAN / c-TF-IDF stack to track how climate adaptation research has evolved across four IPCC report cycles (AR4, AR5, AR6, Post-AR6).**

---

## Overview

Climate adaptation research has grown dramatically since the IPCC Fourth Assessment Report (AR4) in 2007. This project uses BERTopic neural topic modelling to analyse 4,759 peer-reviewed abstracts from the OpenAlex database, spanning 2000-2024, to answer three questions:

1. **What are the dominant topics in climate adaptation research?** BERTopic extracts 63 coherent topics covering drought stress, sea level rise, food security, flood risk, biodiversity, policy governance, and more.

2. **How have topic priorities shifted across IPCC report cycles?** Temporal analysis shows how each report mobilised specific research streams, with AR5/AR6 (2014-2021) accounting for 50-67% of all documents in most topics.

3. **Which emerging topics grew most rapidly in the AR6 period?** Wildfire, urban heat, and infrastructure adaptation (T17-T19) show the sharpest recent growth, reflecting priorities introduced in IPCC AR6 Working Group II.

This project directly extends the MSc thesis methodology (BERTopic on 6,555 SDG-related abstracts, Dalarna University 2025) to a new domain with direct relevance to the DEPOPLAND research programme at ETH Zurich, which uses text corpora to build indicators of population-environment dynamics.

---

## Key Results

### Topic Structure

| Topic | Keywords | Documents | Interpretation |
|---|---|---|---|
| T0 | drought, stress, plant | 476 | Plant-level drought stress, agronomy |
| T1 | sea, sea level, level rise | 443 | Coastal inundation and SLR projections |
| T2 | farmers, food, crop | 443 | Agricultural adaptation and food security |
| T3 | flood, flood risk, risk | 142 | Flood hazard assessment |
| T4 | species, conservation, range | 140 | Biodiversity under climate change |
| T5 | precipitation, extremes, model | 112 | Extreme precipitation modelling |
| T6 | adaptation, policy, governance | 90 | Institutional adaptation frameworks |
| T7 | fisheries, fish, marine | 82 | Marine ecosystem adaptation |
| T17 | wildfire, forest, forests | 42 | Emerging: wildfire risk |
| T18 | cities, urban, plans | 42 | Emerging: urban adaptation |
| T19 | infrastructure, transport, systems | 42 | Emerging: infrastructure resilience |

**Total: 63 topics, 4,759 documents, 24.3% outlier rate**

### IPCC Report Cycle Effect

The most consistent finding across all 15 analysed topics is that AR5/AR6 period (2014-2021) accounts for 44-67% of all documents, regardless of topic. This confirms that IPCC report cycles drive the volume of the entire climate adaptation research community simultaneously, rather than shifting attention between subtopics. T11 (drought risk) shows the highest AR5/AR6 concentration at 67%, suggesting it is the most closely tied to recent IPCC adaptation frameworks.

### Temporal Trends

- **T0 drought/plant** was already an established research stream in 2000-2005, predating modern climate adaptation framing.
- **T1 sea level rise** shows the sharpest acceleration after AR5 (2013), peaking around 2020-2021.
- **T2 farmers/food** shows sustained growth throughout the full 25-year period.
- **Post-AR6 dip (2022-2024)** is visible across all topics, reflecting publication lag rather than declining research interest - abstracts published in 2022-2024 are still accumulating in academic databases.

---

## Figures

### Fig 1 - Top 20 BERTopic Topics by Document Count

*The three dominant topics (T0 drought/plant, T1 sea level, T2 farmers/food) each contain 440-476 documents, roughly 3 times larger than the next cluster. This gap reflects the three structural pillars of IPCC adaptation science: biological and agricultural stress responses, coastal risk, and food security. Topics T17-T19 at the bottom (42 documents each) represent emerging themes that grew sharply during the AR6 period.*

![Fig 1 - Topic Frequency](outputs/figures/fig1_topic_frequency.png)

---

### Fig 2 - Climate Adaptation Topic Trends Over Time (2000-2024)

*Topic frequency per year for the 8 largest topics, with vertical markers at IPCC report releases (AR4 2007, AR5 2013, AR6 2021). Key observations: T0 drought/stress shows early activity predating AR4, indicating long-standing agricultural science interest. T1 sea level rise accelerates most sharply after AR5 and peaks at AR6, reflecting the heightened coastal focus of recent IPCC reports. T2 farmers/food shows the most sustained growth across the full period. The post-AR6 dip in 2022-2024 reflects database indexing lag, not declining research activity.*

![Fig 2 - Topics Over Time](outputs/figures/fig2_topics_over_time.png)

---

### Fig 3 - Topic Distribution Across IPCC Report Periods

*Left panel: raw document counts per topic per IPCC period. Right panel: row-normalised proportions showing how each topic's attention shifted across report cycles. Every topic shows the same structural pattern - minimal pre-AR4 presence, moderate AR4 period, dominant AR5/AR6 concentration, then Post-AR6 decline. This parallel structure confirms that IPCC reports mobilise the entire adaptation research community simultaneously. T11 drought risk shows the highest AR5/AR6 concentration (67%), identifying it as the most closely tied to recent policy frameworks.*

![Fig 3 - IPCC Period Heatmap](outputs/figures/fig3_ipcc_period_heatmap.png)

---

### Fig 4 - Publication Volume Trends by Year and Subcategory

*Left: overall publication volume with IPCC period shading. Growth is near-zero before 2005, accelerates from AR4 (2007), and reaches a peak of approximately 360 papers per year around 2020-2021. Right: stacked area chart by subcategory showing that all research streams grow in parallel proportion throughout the period - no single subcategory has displaced others. Policy and Governance and Flood and Water Risk dominate by volume throughout.*

![Fig 4 - Publication Trend](outputs/figures/fig4_publication_trend.png)

---

### Fig 5 - c-TF-IDF Word Importance Scores for Top 6 Topics

*Class-based TF-IDF scores for the top 10 words in each of the 6 largest topics. Topic separation is clean and interpretable. T0 includes "genes, root, traits" showing it captures plant biology rather than just climatological drought. T1 includes "slr, ice" confirming cryosphere-coastal coupling. T4 species/conservation includes "extinction, thermal" capturing biodiversity loss under warming. T5 precipitation includes "simulations, indices" identifying it as the climate modelling topic. Zero word overlap between topics confirms robust topic separation.*

![Fig 5 - Topic Words](outputs/figures/fig5_topic_words.png)

---

## Methodology

### 1. Data Collection

Abstracts were downloaded from the OpenAlex API (free, no key required) using 10 search queries covering the breadth of climate adaptation research:

```
climate adaptation, climate change adaptation, climate resilience,
climate vulnerability, climate risk assessment, extreme weather adaptation,
flood risk adaptation, drought adaptation, sea level rise adaptation,
climate change mitigation adaptation
```

**Raw download:** 5,930 abstracts before deduplication.
**After deduplication and quality filtering:** 4,759 documents (2000-2024).
**Mean document length:** 238 words (title + abstract concatenated).

OpenAlex abstracts are stored as inverted indices (word to position mapping). The preprocessing script reconstructs continuous text from the inverted index format before any NLP processing.

### 2. Preprocessing

- Title and abstract concatenated into a single document per paper
- Text cleaning: URL removal, special character normalisation, whitespace normalisation
- Minimum 60-word filter to exclude very short abstracts
- Exact duplicate removal on document text
- IPCC period labels assigned: Pre-AR4 (before 2007), AR4 period (2007-2013), AR5/AR6 period (2014-2021), Post-AR6 (2022-2024)
- Keyword-based subcategory assignment across 8 thematic areas

### 3. BERTopic Pipeline

The BERTopic pipeline (Grootendorst 2022) consists of four sequential components:

**Step 1 - Sentence Embeddings.** Documents are encoded using `all-MiniLM-L6-v2` (Wang et al. 2020), producing 384-dimensional dense vector representations. This is the same model used in the MSc thesis (Pokhrel 2025), enabling direct methodological comparison between the SDG corpus and the climate adaptation corpus.

**Step 2 - Dimensionality Reduction via UMAP.** The 384-dimensional embeddings are reduced to 5 dimensions using UMAP (McInnes et al. 2018) with cosine metric, 15 nearest neighbours, and minimum distance 0. This preserves local neighbourhood structure while compressing the high-dimensional space to make clustering tractable.

**Step 3 - Clustering via HDBSCAN.** The reduced embeddings are clustered using HDBSCAN (Campello et al. 2013) with minimum cluster size 15 and minimum samples 10. HDBSCAN identifies variable-density clusters and assigns outlier documents to topic -1. The 24.3% outlier rate is typical for heterogeneous scientific text corpora.

**Step 4 - Topic Representation via c-TF-IDF.** Class-based TF-IDF (Grootendorst 2022) computes word importance scores for each cluster by treating all documents in a cluster as a single document and applying TF-IDF against the full corpus. This produces interpretable topic labels without requiring manual annotation.

### 4. Temporal Analysis

Topics over time are computed using BERTopic's built-in `topics_over_time` method, which aggregates topic frequency per year bin with evolution tuning (smooths topic representations over time to capture semantic drift) and global tuning (anchors representations to the global topic model to prevent topic drift).

### 5. Comparison with MSc Thesis Pipeline

| Parameter | MSc Thesis (SDG corpus) | This Project (IPCC corpus) |
|---|---|---|
| Embedding model | all-MiniLM-L6-v2 | all-MiniLM-L6-v2 |
| Documents | 6,555 abstracts | 4,759 abstracts |
| Domain | SDG research, Nepal focus | Climate adaptation, global |
| Topics found | 230 clusters | 63 topics |
| Temporal span | Not specified | 2000-2024 |
| UMAP components | Not specified | 5 |
| HDBSCAN min cluster | Not specified | 15 |
| Outlier rate | Not specified | 24.3% |

The same core pipeline produces a more compact topic structure on the climate corpus (63 vs 230 topics), reflecting the tighter semantic focus of climate adaptation literature compared to the broader SDG literature.

---

## Relevance to PhD Research

This project connects directly to the DEPOPLAND research programme at ETH Zurich (Dr. Maarten van Strien), which uses large text corpora to build quantitative indicators of population-environment dynamics and land use change.

**Direct methodological overlap:** The DEPOPLAND position involves applying NLP and topic modelling to GDELT and similar text corpora to extract indicators of social and environmental change. This project demonstrates exactly that capability on a scientific literature corpus, using the same BERTopic architecture that would be applied to news and policy text.

**Temporal indicator construction:** The topics-over-time analysis (Fig 2, Fig 3) demonstrates how topic frequency can be used as a quantitative indicator of research attention, comparable to how GDELT event frequency serves as an indicator of real-world activity. The IPCC period labels in Fig 3 show how external policy events (report releases) drive measurable shifts in indicator values.

**SDG and climate nexus:** The MSc thesis mapped 6,555 abstracts to all 17 UN SDGs using BERTopic, establishing competence in SDG-climate text analysis. This project extends that work specifically to climate adaptation literature, directly relevant to DEPOPLAND's focus on sustainable development and environmental change indicators.

**Scale and reproducibility:** The full pipeline from data download to topic modelling to visualisation runs in under 15 minutes, is fully reproducible with a fixed random seed, and produces results consistent with published climate adaptation literature reviews.

---

## Project Structure

```
ipcc-climate-nlp/
├── data/
│   ├── raw/
│   │   └── climate_abstracts_raw.csv       # 4,771 raw abstracts from OpenAlex
│   └── processed/
│       ├── climate_abstracts_clean.csv      # 4,759 cleaned documents with metadata
│       └── documents.txt                    # Plain text document list for BERTopic
├── src/
│   ├── fetch_data.py                        # OpenAlex API download (10 queries)
│   ├── preprocess.py                        # Text cleaning, IPCC period labelling
│   ├── bertopic_model.py                    # BERTopic pipeline + topics over time
│   └── visualise.py                         # All 5 figures
├── outputs/
│   ├── figures/                             # 5 publication-quality PNG figures
│   └── results/
│       ├── documents_with_topics.csv        # Document-level topic assignments
│       ├── topic_info.csv                   # Topic summary (count, words)
│       ├── topics_over_time.csv             # Temporal frequency per topic
│       ├── topic_by_ipcc_period.csv         # Cross-tabulation by IPCC period
│       ├── topic_by_subcategory.csv         # Cross-tabulation by subcategory
│       └── bertopic_model/                  # Saved BERTopic model (safetensors)
├── requirements.txt
└── README.md
```

---

## Live App

The interactive Streamlit app is deployed and publicly accessible:

**[https://ipcc-climate-nlp-bwgcksyqzzgqomjqe9mwxv.streamlit.app/](https://ipcc-climate-nlp-bwgcksyqzzgqomjqe9mwxv.streamlit.app/)**

Features:
- Overview tab: publication volume trends, IPCC period distribution, subcategory breakdown
- Topics tab: top 25 topics bar chart, keyword search across all 63 topics
- Trends tab: interactive topic frequency over time with IPCC report markers, period comparison heatmap
- Documents tab: searchable document explorer filtered by topic, year, subcategory, and keyword

No installation required - runs directly in the browser.

---

## How to Run Locally

```bash
git clone https://github.com/PrabinPokhrel/ipcc-climate-nlp.git
cd ipcc-climate-nlp

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python src/fetch_data.py        # Download abstracts from OpenAlex (~2 min)
python src/preprocess.py        # Clean and label documents (~30 sec)
python src/bertopic_model.py    # Fit BERTopic model (~8 min on CPU)
python src/visualise.py         # Generate all figures (~1 min)
```

**Note on first run:** `bertopic_model.py` downloads the `all-MiniLM-L6-v2` sentence transformer model (~90 MB) from HuggingFace on first run. Subsequent runs use the cached model.

**Estimated total runtime:** 12-15 minutes on a standard laptop CPU.

---

## Dependencies

```
bertopic==0.17.4
sentence-transformers==5.6.0
umap-learn==0.5.12
hdbscan==0.8.44
torch==2.12.1
transformers==5.12.1
scikit-learn==1.9.0
pandas==3.0.3
numpy==2.4.6
matplotlib==3.11.0
seaborn==0.13.2
requests==2.34.2
```

---

## References

- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv:2203.05794.
- McInnes, L., Healy, J. and Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426.
- Campello, R.J.G.B., Moulavi, D. and Sander, J. (2013). Density-based clustering based on hierarchical density estimates. ECML PKDD 2013, Lecture Notes in Computer Science, 7908, 160-172.
- Wang, L. et al. (2020). MINILM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers. NeurIPS 2020.
- Priem, J., Piwowar, H. and Orr, R. (2022). OpenAlex: A fully-open index of the world's research works. arXiv:2205.01833.
- Pokhrel, P. (2025). Analysis of trends in SDG-related studies using topic modelling: A case study of Nepal. MSc thesis, Dalarna University.
- IPCC (2021). Sixth Assessment Report, Working Group II: Impacts, Adaptation and Vulnerability. Cambridge University Press.
- IPCC (2014). Fifth Assessment Report, Working Group II: Impacts, Adaptation, and Vulnerability. Cambridge University Press.

---

## Author

**Prabin Pokhrel**
MSc Microdata Analysis (Business Intelligence, EQF Level 7), Dalarna University, Sweden
BSc Statistics, Tribhuvan University, Nepal

[GitHub: PrabinPokhrel](https://github.com/PrabinPokhrel) | [LinkedIn](https://linkedin.com/in/prabinpokhrel) | prabinpokhrel261@gmail.com
