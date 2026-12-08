# Clothing RAG Analyzer

Content-based outfit recommendation over a clothing-rental catalogue (`outfits.csv`, ~18k items). The scripts clean the data, store it in SQLite, and recommend similar outfits using tag encodings, price features, and BERT text embeddings.

## Features

- Cleans catalogue data (normalises names, parses tag lists, drops out-of-stock items, imputes missing values)
- Loads data into SQLite (`outfits.db`, table `vibrent_clothes`)
- Recommends similar outfits via nearest-neighbour search
- Optional BERT embeddings of descriptions and tags, with adjustable price sensitivity and description/tag weights

## Project structure

| File | Purpose |
|------|---------|
| `outfits.csv` | Source dataset (id, name, description, prices, `outfit_tags`, `tag_categories`, ...) |
| `outfits.db` | SQLite database generated from the CSV |
| `csv_sqlite.py` | Converts `outfits.csv` to the `vibrent_clothes` table in `outfits.db` |
| `full_working.py` | Pipeline using multi-label tag encoding + scaled prices + PCA + `NearestNeighbors` |
| `full.py` | Extended version (BallTree, transformer embeddings, parallelism) |
| `new.py` | BERT (`bert-base-uncased`) embeddings of descriptions and tags with weighted k-NN recommendations |

## Requirements

- Python 3.9+
- `pandas`, `numpy`, `scikit-learn`, `torch`, `transformers`, `numba`, `joblib`

```bash
pip install pandas numpy scikit-learn torch transformers numba joblib
```

## Usage

Run from the repository root (scripts read `./outfits.csv`).

```bash
# Build the SQLite database from the CSV
python csv_sqlite.py

# Tag/price-based recommender
python full_working.py

# BERT embedding-based recommender (downloads bert-base-uncased on first run)
python new.py
```

`new.py` exposes `recommend_outfits(outfit_name, n, price_sensitivity, description_weight, tags_weight)`.

> Note: `new.py` computes BERT embeddings for every row on startup, which can be slow on CPU.

## Data

Key columns: `name`, `description`, `retailPrice`, `pricePerWeek`, `pricePerMonth`, `outfit_tags` (list of strings such as brand, colour, size, occasion) and `tag_categories`.
