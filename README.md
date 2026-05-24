<p align="center">
  <a href="https://www.uit.edu.vn/" title="University of Information Technology" style="border: none;">
    <img src="https://i.imgur.com/WmMnSRt.png" alt="University of Information Technology (UIT)">
  </a>
</p>

<h1 align="center"><b>CS336 - Recommendation Systems</b></h1>

# **Book Recommendation System — A From-Scratch Comparison**

A learning and experimentation project that builds and compares multiple recommendation strategies entirely from scratch on the public **Book-Crossing** dataset. No high-level recommender libraries are used — every algorithm is implemented with Pandas, Scipy, and Scikit-learn to build a solid intuition for how these methods actually work.

- **Three CF variants** (User-CF, Item-CF, SVD) implemented and evaluated side-by-side
- **Content-Based Filtering** using TF-IDF over book metadata
- **Three Cold-Start strategies** to handle new users with no rating history
- **Three Hybrid strategies** combining CF and Content-Based signals
- Full **dual evaluation** — rating prediction (RMSE, MAE) and ranking quality (Precision@K, Recall@K, NDCG@K)

<p align="center">
  <img src="thumbnail.png" width="600" alt="thumbnail">
</p>

---

## 👥 Group information

| STT | Student ID | Full Name | Role | Github | Email |
| --- | --- | --- | --- | --- | --- |
| 1 | 23521329 | Nguyễn Văn Quyền | Developer | [quyen244](https://github.com/quyen244) | 23521329@gm.uit.edu.vn |

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Key Features](#2-key-features)
3. [Tech Stack](#3-tech-stack)
4. [Dataset](#4-dataset)
5. [Methodology](#5-methodology)
6. [Project Structure](#6-project-structure)
7. [Installation & Setup](#7-installation--setup)
8. [Usage](#8-usage)
9. [Results](#9-results)
10. [References](#10-references)

---

## 1. Project Overview

Recommendation systems are at the core of modern digital platforms, yet the internals of classic approaches are often hidden behind library abstractions. This project strips those abstractions away and reimplements the most common families of recommendation algorithms from first principles, then evaluates them rigorously on a real-world dataset.

**Goals:**
- Understand the mathematical foundations of collaborative filtering, content-based filtering, and hybrid methods by implementing each from scratch.
- Measure and compare all approaches under a consistent evaluation framework covering both rating-prediction accuracy and top-N ranking quality.
- Gain practical experience with the Book-Crossing dataset's sparsity challenges (99.82% sparse after filtering).
- Produce a clean, modular codebase that serves as a reference for future experiments.

---

## 2. Key Features

### Collaborative Filtering (`models/collaborative.py`)
| Class | Algorithm |
|---|---|
| `UserCF` | Cosine similarity on mean-centered user vectors; top-K neighbour weighted prediction |
| `ItemCF` | Cosine similarity on item vectors (transposed matrix); user's rated-item neighbours drive prediction |
| `SVDRecommender` | Truncated SVD via `scipy.sparse.linalg.svds`; reconstructs the full rating matrix; clips to [1, 10] |

All three share a uniform API: `.fit(train_df)`, `.predict(user_id, isbn)`, `.recommend(user_id, n)`.

### Content-Based Filtering (`models/content_based.py`) — _planned_
- **TF-IDF baseline** — vectorises concatenated `title + author + publisher`, computes cosine similarity between books.
- **Enriched variant** — extends metadata with genres / descriptions from a supplementary source.

### Cold-Start Strategies (`models/cold_start.py`) — _planned_
| Class | Strategy |
|---|---|
| `PopularityRecommender` | Recommend globally most-rated / highest-rated books |
| `DemographicRecommender` | Filter by user `age` and `country` before applying popularity ranking |
| `OnboardingRecommender` | Simulate a brief preference elicitation flow |

### Hybrid Strategies (`models/hybrid.py`) — _planned_
| Class | Combination method |
|---|---|
| `WeightedHybrid` | Linear interpolation of CF and Content-Based scores (tunable α) |
| `SwitchingHybrid` | Use Content-Based for cold users; switch to CF once sufficient history exists |
| `CascadeHybrid` | CF generates candidates; Content-Based re-ranks them |

### Shared Utilities (`src/`)
- **`data_loader.py`** — loads the three raw Book-Crossing CSVs (`;`-separated, ISO-8859-1), renames columns to `snake_case`, cleans ages and publication years, separates explicit (1-10) from implicit (0) ratings.
- **`preprocessor.py`** — iterative sparse filter, stratified per-user train/test split (80/20), sparse CSR matrix builder, sparsity calculator.
- **`evaluator.py`** — `rmse`, `mae`, `precision_at_k`, `recall_at_k`, `ndcg_at_k`, plus batch helpers `evaluate_rating_prediction` and `evaluate_ranking`.

---

## 3. Tech Stack

| Layer | Libraries |
|---|---|
| Data manipulation | `pandas >= 2.0`, `numpy >= 1.24` |
| Sparse linear algebra | `scipy >= 1.11` (`csr_matrix`, `svds`) |
| Similarity & ML utilities | `scikit-learn >= 1.3` (`cosine_similarity`, `train_test_split`) |
| Visualisation | `matplotlib >= 3.7`, `seaborn >= 0.12` |
| Notebooks | `jupyter >= 1.0`, `notebook >= 7.0` |
| Demo app | `streamlit >= 1.28` |
| Progress bars | `tqdm >= 4.65` |

No high-level recommender libraries (Surprise, LightFM, Implicit, etc.) are used anywhere in the project.

---

## 4. Dataset

**Book-Crossing** — a public dataset collected from the Book-Crossing community.

| File | Description |
|---|---|
| `BX-Users.csv` | 278,858 users with anonymised IDs, self-reported age and location |
| `BX-Books.csv` | 271,379 books with ISBN, title, author, publication year, publisher |
| `BX-Book-Ratings.csv` | 1,149,780 ratings; value 0 = implicit interaction, 1–10 = explicit |

**After preprocessing and filtering** (≥ 5 ratings per user and per book, explicit only):

| Stat | Value |
|---|---|
| Ratings | 118,668 |
| Users | 7,025 |
| Books | 9,432 |
| Matrix sparsity | 99.82% |

**Why threshold = 5?** A threshold of 20 (common in literature) eliminates the entire dataset — only 4.8% of Book-Crossing users have 20 or more explicit ratings.

**Ground truth for ranking evaluation:** a book is considered "relevant" if its rating in the test set is ≥ 7.

---

## 5. Methodology

### Pipeline

```
Raw CSVs → clean_books / clean_users / clean_ratings
         → filter_sparse (iterative, min 5/5)
         → train_test_split_ratings (80/20, stratified by user)
         → build_user_item_matrix (CSR)
         → fit model
         → evaluate_rating_prediction + evaluate_ranking
```

### Collaborative Filtering — key design choices

- **Mean-centering (UserCF):** subtract each user's average before computing cosine similarity to remove rating-scale bias.
- **Item similarity (ItemCF):** computed on the transposed user-item matrix so each item is represented by its column of user ratings.
- **Truncated SVD:** `n_factors=50` by default; reconstructed matrix is clipped to [1, 10]; `k` is clamped to `min(shape) - 1` to stay within SciPy's `svds` constraints.
- **Neighbour count:** `k_neighbors=40` for both UserCF and ItemCF; sensitivity analysis is included in the notebook.

### Evaluation metrics

| Metric | Purpose |
|---|---|
| RMSE | Rating prediction accuracy (penalises large errors) |
| MAE | Rating prediction accuracy (average absolute error) |
| Precision@10 | Fraction of top-10 recommendations that are relevant |
| Recall@10 | Fraction of all relevant books captured in top-10 |
| NDCG@10 | Ranking quality, rewarding hits higher in the list |

---

## 6. Project Structure

```
Recommendation/
├── data/
│   ├── raw/                        ← Place the three BX CSVs here (not committed)
│   └── processed/                  ← Auto-generated by 01_eda.ipynb
│       ├── users_clean.csv
│       ├── books_clean.csv
│       ├── ratings_explicit.csv
│       ├── ratings_implicit.csv
│       └── ratings_filtered.csv
│
├── notebooks/
│   ├── 01_eda.ipynb                ← EDA, cleaning decisions, sparsity analysis
│   ├── 02_collaborative_filtering.ipynb  ← UserCF / ItemCF / SVD comparison
│   ├── 03_content_based.ipynb      ← TF-IDF baseline + enriched variant (planned)
│   ├── 04_cold_start.ipynb         ← Popularity / Demographic / Onboarding (planned)
│   ├── 05_hybrid.ipynb             ← Weighted / Switching / Cascade hybrids (planned)
│   └── 06_final_comparison.ipynb   ← All approaches head-to-head (planned)
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py              ← load_raw, clean_*, save/load_processed
│   ├── preprocessor.py             ← filter_sparse, train_test_split, build_user_item_matrix
│   └── evaluator.py                ← rmse, mae, precision/recall/ndcg @K, batch helpers
│
├── models/
│   ├── __init__.py
│   ├── collaborative.py            ← UserCF, ItemCF, SVDRecommender
│   ├── content_based.py            ← TFIDFRecommender, EnrichedContentRecommender (planned)
│   ├── cold_start.py               ← PopularityRecommender, Demographic, Onboarding (planned)
│   └── hybrid.py                   ← WeightedHybrid, SwitchingHybrid, CascadeHybrid (planned)
│
├── app/
│   └── streamlit_app.py            ← Interactive demo (planned)
│
├── reports/
│   └── figures/                    ← Saved plots from notebooks
│
├── requirements.txt
└── README.md
```

---

## 7. Installation & Setup

### Prerequisites

- Python 3.10+ (project developed on Python 3.14)
- The three Book-Crossing CSV files (see Data Setup below)

### Step 1 — Clone and create a virtual environment

```bash
git clone <repo-url>
cd Recommendation

python -m venv venv

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download and place the dataset

1. Download the Book-Crossing dataset from Kaggle:  
   **[ymaricar/cbu-book-crossing-dataset](https://www.kaggle.com/datasets/ymaricar/cbu-book-crossing-dataset)**

2. Place the following three files into `data/raw/`:
   ```
   data/raw/BX-Users.csv
   data/raw/BX-Books.csv
   data/raw/BX-Book-Ratings.csv
   ```

---

## 8. Usage

### Run the EDA notebook (required first — generates processed CSVs)

```bash
jupyter notebook notebooks/01_eda.ipynb
```

This saves five CSVs to `data/processed/` that all subsequent notebooks depend on.

### Run the notebooks in order

```bash
jupyter notebook
```

| Notebook | What it covers |
|---|---|
| `01_eda.ipynb` | Load, clean, analyse, filter, save processed data |
| `02_collaborative_filtering.ipynb` | Train UserCF / ItemCF / SVD; evaluate; sensitivity analysis |
| `03_content_based.ipynb` | TF-IDF baseline and enriched content-based _(planned)_ |
| `04_cold_start.ipynb` | Popularity, Demographic, Onboarding strategies _(planned)_ |
| `05_hybrid.ipynb` | Weighted, Switching, Cascade hybrids _(planned)_ |
| `06_final_comparison.ipynb` | All approaches head-to-head, radar chart, final verdict _(planned)_ |

### Use the source modules directly

```python
from src.data_loader import load_processed
from src.preprocessor import train_test_split_ratings
from models.collaborative import SVDRecommender

ratings = load_processed("ratings_filtered")
train, test = train_test_split_ratings(ratings)

model = SVDRecommender(n_factors=50).fit(train)

# Get top-10 recommendations for a user
recs = model.recommend(user_id=276729, n=10)

# Predict a specific rating
pred = model.predict(user_id=276729, isbn="0316666343")
```

### Run the Streamlit demo _(planned)_

```bash
streamlit run app/streamlit_app.py
```

---

## 9. Results

### Collaborative Filtering (Phase 2 — complete)

Evaluated on the 20% held-out test set. Ground truth for ranking: ratings ≥ 7 in the test set.

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| UserCF | 1.9295 | 1.4632 | 0.0020 | 0.0073 | 0.0051 |
| ItemCF | 2.0129 | 1.4715 | 0.0008 | 0.0029 | 0.0019 |
| **SVD** | **1.5969** | **1.2126** | **0.0050** | **0.0163** | **0.0123** |

SVD dominates all five metrics. The low absolute ranking scores (P@10 < 1%) are expected given 99.82% matrix sparsity — the system has very few signal-rich neighbours to leverage.

> Content-Based, Cold-Start, Hybrid, and final comparison results will be added as each phase completes.

---

## 10. References

- Ziegler, C.-N., McNee, S. M., Konstan, J. A., & Lausen, G. (2005). *Improving Recommendation Lists Through Topic Diversification*. WWW 2005. _(Book-Crossing dataset origin)_
- Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems*. IEEE Computer.
- Ricci, F., Rokach, L., & Shapira, B. (2015). *Recommender Systems Handbook* (2nd ed.). Springer.
- Book-Crossing dataset on Kaggle: [ymaricar/cbu-book-crossing-dataset](https://www.kaggle.com/datasets/ymaricar/cbu-book-crossing-dataset)
