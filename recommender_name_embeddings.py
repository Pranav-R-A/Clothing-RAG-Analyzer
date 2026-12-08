"""Outfit recommender: tag/price PCA features + DistilBERT name embeddings, BallTree search."""
import ast
import os
import sqlite3

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import BallTree
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from transformers import AutoModel, AutoTokenizer

from llm_explainer import print_explanation

CSV_PATH = "./outfits.csv"
DB_PATH = "./outfits.db"
EMBEDDING_CACHE = "./name_embeddings.npy"
MODEL_NAME = "distilbert-base-uncased"
PRICE_COLUMNS = ["retailPrice", "pricePerWeek", "pricePerMonth"]
UNAVAILABLE_KEYWORDS = ["out of stock", "not available", "sold", "oos"]


def load_catalogue():
    df = pd.read_csv(CSV_PATH, encoding="ISO-8859-1")
    df["name"] = df["name"].astype(str).str.strip().str.lower()
    df["outfit_tags"] = df["outfit_tags"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )
    df = df[~df["name"].str.contains("|".join(UNAVAILABLE_KEYWORDS), case=False, na=False)]
    for col in PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Reset the index so every feature matrix below is aligned with df positions
    return df.dropna(subset=PRICE_COLUMNS).reset_index(drop=True)


def save_to_sqlite(df):
    out = df.copy()
    out["outfit_tags"] = out["outfit_tags"].apply(", ".join)
    with sqlite3.connect(DB_PATH) as conn:
        out.to_sql("vibrent_clothes", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_name ON vibrent_clothes (name);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_retailPrice ON vibrent_clothes (retailPrice);")


def l2_normalize(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def build_structured_features(df):
    tags_encoded = MultiLabelBinarizer().fit_transform(df["outfit_tags"])
    matrix = np.hstack([df[PRICE_COLUMNS].to_numpy(dtype=float), tags_encoded])
    scaled = np.nan_to_num(StandardScaler().fit_transform(matrix))
    pca = PCA(n_components=min(50, scaled.shape[1]))
    return l2_normalize(pca.fit_transform(scaled))


class NameEncoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME).eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=64):
        chunks = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start:start + batch_size],
                return_tensors="pt", padding=True, truncation=True, max_length=64,
            )
            hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            chunks.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())  # mean pooling
        return l2_normalize(np.vstack(chunks))


def load_name_embeddings(encoder, names):
    if os.path.exists(EMBEDDING_CACHE):
        cached = np.load(EMBEDDING_CACHE)
        if cached.shape[0] == len(names):
            return cached
    embeddings = encoder.encode(names)
    np.save(EMBEDDING_CACHE, embeddings)
    return embeddings


class OutfitRecommender:
    def __init__(self, name_weight=1.0, candidate_pool=100):
        self.df = load_catalogue()
        save_to_sqlite(self.df)
        self.encoder = NameEncoder()
        self.name_embeddings = load_name_embeddings(self.encoder, self.df["name"].tolist())
        structured = build_structured_features(self.df)
        self.features = np.hstack([structured, name_weight * self.name_embeddings])
        self.tree = BallTree(self.features, leaf_size=40)
        self.tag_sets = [set(tags) for tags in self.df["outfit_tags"]]
        self.price_std = float(self.df["retailPrice"].std()) or 1.0
        self.candidate_pool = candidate_pool
        self.history = []

    def find_outfit(self, query):
        query = query.strip().lower()
        if not query:
            return None
        matches = self.df.index[self.df["name"].str.contains(query, regex=False)]
        if len(matches):
            return int(matches[0])
        similarities = self.name_embeddings @ self.encoder.encode([query])[0]
        return int(np.argmax(similarities))

    def add_to_history(self, query):
        idx = self.find_outfit(query)
        if idx is None:
            return None
        if idx in self.history:
            self.history.remove(idx)
        self.history.append(idx)  # most recent last
        return idx

    def recommend(self, n=10, price_sensitivity=0.2, tag_sensitivity=0.3):
        if not self.history:
            print("No outfit history yet. Search for an outfit first.")
            return None
        if price_sensitivity < 0 or tag_sensitivity < 0 or price_sensitivity + tag_sensitivity > 1:
            raise ValueError("price_sensitivity and tag_sensitivity must be >= 0 and sum to <= 1")

        weights = np.linspace(1, 2, len(self.history))  # recent searches count more
        query_vec = np.average(self.features[self.history], axis=0, weights=weights).reshape(1, -1)
        target_price = np.average(self.df.loc[self.history, "retailPrice"], weights=weights)

        k = min(len(self.df), self.candidate_pool + len(self.history))
        distances, indices = self.tree.query(query_vec, k=k)
        seen = set(self.history)
        pairs = [(i, d) for i, d in zip(indices[0], distances[0]) if i not in seen]
        if not pairs:
            print("No candidates found.")
            return None
        candidates = np.array([i for i, _ in pairs])
        dist = np.array([d for _, d in pairs])

        feature_score = 1 - dist / max(dist.max(), 1e-12)
        tag_score = np.array([
            np.mean([
                len(self.tag_sets[c] & self.tag_sets[h]) / max(len(self.tag_sets[c] | self.tag_sets[h]), 1)
                for h in self.history
            ])
            for c in candidates
        ])
        price_diff = np.abs(self.df.loc[candidates, "retailPrice"].to_numpy() - target_price)
        price_score = np.exp(-price_diff ** 2 / (2 * self.price_std ** 2))

        score = (
            (1 - price_sensitivity - tag_sensitivity) * feature_score
            + tag_sensitivity * tag_score
            + price_sensitivity * price_score
        )
        top = candidates[np.argsort(-score)[:n]]

        result = self.df.loc[top, ["name", "retailPrice", "outfit_tags"]].copy()
        result["outfit_tags"] = result["outfit_tags"].apply(", ".join)
        result = result.sort_values("retailPrice")
        result["retailPrice"] = result["retailPrice"].apply(lambda x: f"${x:,.2f}")
        return result


def main():
    recommender = OutfitRecommender()
    while True:
        user_input = input("Enter outfit name (type 'done' to finish searching): ").strip()
        if user_input.lower() == "done":
            break
        idx = recommender.add_to_history(user_input)
        if idx is None:
            continue
        print(f"Matched: {recommender.df.loc[idx, 'name']}")
        print(recommender.recommend(n=10))

    if recommender.history:
        count = input("Number of final recommendations: ").strip()
        final = recommender.recommend(n=int(count) if count.isdigit() else 10)
        print(final)
        print_explanation([recommender.df.loc[i, "name"] for i in recommender.history], final)


if __name__ == "__main__":
    main()
