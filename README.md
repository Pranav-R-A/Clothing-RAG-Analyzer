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
| `csv_to_sqlite.py` | Converts `outfits.csv` to the `vibrent_clothes` table in `outfits.db` |
| `recommender_tags_pca.py` | Method 1: tags + prices, PCA, cosine k-NN |
| `recommender_name_embeddings.py` | Method 2: Method 1 plus DistilBERT name embeddings, BallTree |
| `recommender_bert.py` | Method 3: BERT description/tag embeddings, weighted k-NN |
| `rag_chat.py` | Natural-language RAG chat: Ollama query parsing, TF-IDF retrieval, grounded answers |
| `llm_explainer.py` | Shared Ollama client and recommendation explainer |

## Methods explored

All methods share the same preprocessing and interactive loop: clean the CSV and drop out-of-stock items, type outfit names to build a history, then request final recommendations.

### 1. Tags and prices (`recommender_tags_pca.py`)
1. Load into SQLite and encode tags with `MultiLabelBinarizer`.
2. Impute missing values; scale the price columns plus the tag matrix with `StandardScaler`.
3. Reduce to at most 50 dimensions with `PCA`.
4. Fit brute-force cosine `NearestNeighbors`.
5. Resolve the typed name with a SQL `LIKE` query.
6. Average the history vectors (recent items weighted more) and take the 30 nearest neighbours.
7. Re-rank by distance, Gaussian price proximity and tag cosine similarity.
8. Mix in previous recommendations, shuffle, keep the top `n`, sort by price.

### 2. Name embeddings (`recommender_name_embeddings.py`)
1. Same cleaning as Method 1 (price/tag features, scaling, PCA to at most 50 dims), L2-normalised.
2. Embed outfit names with `distilbert-base-uncased` (batched, mean pooling, L2-normalised); embeddings are cached in `name_embeddings.npy`.
3. Concatenate both into one feature vector per outfit and index it with a `BallTree`.
4. Typed names resolve by substring match, falling back to cosine similarity over the name embeddings.
5. Query the tree with the recency-weighted average of the history vectors (100 candidates, history excluded).
6. Score each candidate as `(1 - p - t) * feature similarity + t * mean tag Jaccard + p * Gaussian price proximity`, where `p` is `price_sensitivity` and `t` is `tag_sensitivity` (must sum to at most 1).
7. Return the top `n`, sorted by price. Results are deterministic.

### 3. Semantic text embeddings (`recommender_bert.py`)
1. Embed each description and each tag string separately with `bert-base-uncased` (CLS token).
2. Average the history embeddings and run two brute-force Euclidean k-NN searches (descriptions, tags).
3. Score candidates as `w_desc/(1+d_desc) + w_tags/(1+d_tags)`.
4. Re-rank by Gaussian price proximity to the average history price and keep the top `n`.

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
python csv_to_sqlite.py

# Method 1: tag/price-based recommender
python recommender_tags_pca.py

# Method 2: tags/prices + name embeddings (BallTree)
python recommender_name_embeddings.py

# Method 3: BERT embedding-based recommender (downloads bert-base-uncased on first run)
python recommender_bert.py
```

`recommender_bert.py` exposes `recommend_outfits(outfit_name, n, price_sensitivity, description_weight, tags_weight)`.

> Note: `recommender_bert.py` computes BERT embeddings for every row on startup, which can be slow on CPU.

## Natural-language RAG chat (`rag_chat.py`)

Ask for outfits in plain English; a local Ollama model grounds its answers in the catalogue.

1. **Understand** – Ollama turns the message (plus recent chat turns, so "something cheaper" works) into search keywords and optional `max_price`/`min_price`.
2. **Retrieve** – hybrid search over name, description and tags: Ollama embeddings (`nomic-embed-text`, so "gown" finds dresses) blended 60/40 with TF-IDF keywords; price filters applied; size variants de-duplicated. Catalogue embeddings are built once on first run (`ollama pull nomic-embed-text`) and cached in `embeddings_<model>.npy`.
3. **Generate** – Ollama recommends from the retrieved items only.

```bash
python rag_chat.py            # needs Ollama running
python rag_chat.py --no-embed # LLM, but TF-IDF-only retrieval
python rag_chat.py --no-llm   # no Ollama at all (TF-IDF retrieval only)
```

Requires `pandas`, `numpy` and `scikit-learn`. Falls back to TF-IDF retrieval if embeddings fail, and to a plain list of matches if the chat model is unreachable. Set `OLLAMA_EMBED_MODEL` to use a different embedding model.

## LLM explanations (Ollama)

After the final recommendations, each script asks a local Ollama model (`llm_explainer.py`) to explain why the items suit the search history and suggest an outfit combination. It uses only the retrieved items, needs no extra Python packages, and is skipped silently if Ollama isn't running.

```bash
ollama pull llama3.1 && ollama serve
python recommender_bert.py            # LLM on
python recommender_bert.py --no-llm   # LLM off
```

Configure with `OLLAMA_MODEL` (default `llama3.1`) and `OLLAMA_URL` (default `http://localhost:11434`).

## Data

Key columns: `name`, `description`, `retailPrice`, `pricePerWeek`, `pricePerMonth`, `outfit_tags` (list of strings such as brand, colour, size, occasion) and `tag_categories`.
