# Library Book Recommendation System

A from-scratch comparison of Collaborative Filtering, Content-Based Filtering, and Hybrid recommendation strategies using the **Book-Crossing dataset**.

## Approaches Compared

| Approach | Variants |
|---|---|
| Collaborative Filtering | User-CF, Item-CF, SVD |
| Content-Based | TF-IDF baseline, Enriched (genres/descriptions) |
| Cold-Start | Popularity, Demographic, Onboarding simulation |
| Hybrid | Weighted average, Switching, Cascade |

## Stack

- **Python** — Pandas, Scipy, Scikit-learn (no high-level recommender libraries)
- **Evaluation** — RMSE, MAE, Precision@K, Recall@K, NDCG@K
- **Demo** — Streamlit app

## Project Structure

```
Recommendation/
├── data/
│   ├── raw/          ← Place Book-Crossing CSV files here
│   └── processed/    ← Auto-generated cleaned/filtered datasets
├── notebooks/        ← One notebook per approach + EDA
├── src/              ← Shared utilities (loader, preprocessor, evaluator)
├── models/           ← One module per approach
├── app/              ← Streamlit demo
└── reports/figures/  ← Saved plots
```

## Setup

```bash
pip install -r requirements.txt
```

## Data Setup

1. Download the Book-Crossing dataset from Kaggle:
   - Dataset: [ymaricar/cbu-book-crossing-dataset](https://www.kaggle.com/datasets/ymaricar/cbu-book-crossing-dataset)
2. Place the following three files into `data/raw/`:
   - `BX-Users.csv`
   - `BX-Books.csv`
   - `BX-Book-Ratings.csv`

## Notebooks

Run in order:

| Notebook | Description |
|---|---|
| `01_eda.ipynb` | Dataset exploration, sparsity analysis, preprocessing decisions |
| `02_collaborative_filtering.ipynb` | User-CF, Item-CF, SVD comparison |
| `03_content_based.ipynb` | TF-IDF baseline vs enriched content-based |
| `04_cold_start.ipynb` | Popularity vs Demographic vs Onboarding strategies |
| `05_hybrid.ipynb` | Weighted, Switching, Cascade hybrid strategies |
| `06_final_comparison.ipynb` | All approaches head-to-head with final verdict |

## Running the Demo

```bash
streamlit run app/streamlit_app.py
```
