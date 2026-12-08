"""Natural-language RAG chat over the outfit catalogue.

Pipeline per turn:
  1. Understand: Ollama turns the user message (plus chat context) into a search query and price filters.
  2. Retrieve: TF-IDF search over name + description + tags, then apply the filters.
  3. Generate: Ollama answers using only the retrieved items.
If Ollama is unavailable, the raw message is used as the query and the top matches are listed.
"""
import ast
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from llm_explainer import EMBED_MODEL, OLLAMA_MODEL, chat, embed

TOP_K = 5
CANDIDATE_POOL = 200
MAX_TURNS = 6
DENSE_WEIGHT = 0.6  # share of the hybrid score from embeddings; the rest is TF-IDF
EMBED_BATCH = 64
EMBED_CHARS = 600
UNAVAILABLE = ["out of stock", "not available", "sold", "oos"]

PARSE_PROMPT = (
    "Convert the user's clothing request into JSON with keys: "
    '"query" (short search keywords: item type, colour, occasion, season, brand, material; use the '
    'conversation to resolve references like "something cheaper"), '
    '"max_price" (number or null), "min_price" (number or null). '
    "Prices are catalogue retail prices. Output JSON only."
)

ANSWER_PROMPT = (
    "You are a friendly fashion stylist for a clothing-rental service. Answer using ONLY the catalogue "
    "items provided. Recommend the best matches, say briefly why each fits, and mention the price. "
    "If nothing fits, say so and suggest how to rephrase. Never invent items."
)


def load_catalogue(path="./outfits.csv"):
    df = pd.read_csv(path, encoding="ISO-8859-1")
    df = df.dropna(subset=["name"])
    df["name"] = df["name"].astype(str).str.strip()
    df = df[~df["name"].str.contains("|".join(UNAVAILABLE), case=False, na=False)].copy()
    df["tags"] = df["outfit_tags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])
    df["description"] = df["description"].fillna("").astype(str)
    df["retailPrice"] = pd.to_numeric(df["retailPrice"], errors="coerce")
    df["retailPrice"] = df["retailPrice"].fillna(df["retailPrice"].median())
    df["text"] = df["name"] + ". " + df["description"] + " " + df["tags"].apply(" ".join)
    return df.reset_index(drop=True)


def _normalise(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def load_embeddings(df, cache_dir="."):
    """Embed every catalogue row with Ollama, caching to disk. Returns None if embedding fails."""
    cache = os.path.join(cache_dir, f"embeddings_{EMBED_MODEL.replace(':', '_')}.npy")
    if os.path.exists(cache):
        cached = np.load(cache)
        if len(cached) == len(df):
            return cached
    texts = df["text"].str.slice(0, EMBED_CHARS).tolist()
    parts = []
    try:
        for start in range(0, len(texts), EMBED_BATCH):
            parts.append(np.array(embed(texts[start:start + EMBED_BATCH]), dtype=np.float32))
            print(f"\rEmbedding catalogue: {min(start + EMBED_BATCH, len(texts))}/{len(texts)}", end="", flush=True)
    except Exception as exc:
        print(f"\n(Embeddings unavailable, using TF-IDF only: {exc})")
        return None
    print()
    vectors = _normalise(np.vstack(parts))
    np.save(cache, vectors)
    return vectors


class OutfitRAG:
    def __init__(self, df, use_embeddings=True):
        self.df = df
        self.embeddings = load_embeddings(df) if use_embeddings else None
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(df["text"])
        self.messages = []

    def understand(self, user_msg, use_llm=True):
        fallback = {"query": user_msg, "max_price": None, "min_price": None}
        if not use_llm:
            return fallback
        context = [{"role": "system", "content": PARSE_PROMPT}] + self.messages[-MAX_TURNS:]
        context.append({"role": "user", "content": user_msg})
        try:
            parsed = json.loads(chat(context, json_mode=True))
        except Exception:
            return fallback
        if not isinstance(parsed, dict) or not str(parsed.get("query", "")).strip():
            return fallback
        return {
            "query": str(parsed["query"]),
            "max_price": _number(parsed.get("max_price")),
            "min_price": _number(parsed.get("min_price")),
        }

    def _score(self, query):
        sparse = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        sparse = sparse / max(sparse.max(), 1e-12)
        if self.embeddings is None:
            return sparse
        try:
            dense = self.embeddings @ _normalise(np.array(embed([query]), dtype=np.float32))[0]
        except Exception:
            return sparse
        dense = np.clip(dense, 0, None)
        dense = dense / max(dense.max(), 1e-12)
        return DENSE_WEIGHT * dense + (1 - DENSE_WEIGHT) * sparse

    def retrieve(self, query, max_price=None, min_price=None, k=TOP_K):
        scores = self._score(query)
        prices = self.df["retailPrice"].to_numpy()
        if max_price is not None:
            scores = np.where(prices <= max_price, scores, 0)
        if min_price is not None:
            scores = np.where(prices >= min_price, scores, 0)
        top, seen = [], set()
        for i in np.argsort(-scores)[:CANDIDATE_POOL]:
            name = self.df.at[i, "name"].lower()
            if scores[i] > 0 and name not in seen:  # size variants share a name
                seen.add(name)
                top.append(i)
            if len(top) == k:
                break
        return self.df.loc[top], scores[top]

    def ask(self, user_msg, use_llm=True):
        plan = self.understand(user_msg, use_llm)
        hits, _ = self.retrieve(plan["query"], plan["max_price"], plan["min_price"])
        context = "\n".join(
            f"- {r['name']} | price {r['retailPrice']:,.0f} | tags: {', '.join(r['tags'])} | {r['description'][:200]}"
            for _, r in hits.iterrows()
        ) or "(no matching items)"

        answer = None
        if use_llm:
            messages = [{"role": "system", "content": ANSWER_PROMPT}] + self.messages[-MAX_TURNS:]
            messages.append({"role": "user", "content": f"Catalogue items:\n{context}\n\nRequest: {user_msg}"})
            try:
                answer = chat(messages)
            except Exception as exc:
                print(f"(LLM unavailable, showing retrieval only: {exc})")
        if answer is None:
            answer = "Top matches:\n" + context

        self.messages += [{"role": "user", "content": user_msg}, {"role": "assistant", "content": answer}]
        return plan, answer


def _number(value):
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def main():
    import sys

    use_llm = "--no-llm" not in sys.argv
    rag = OutfitRAG(load_catalogue(), use_embeddings=use_llm and "--no-embed" not in sys.argv)
    mode = "hybrid retrieval" if rag.embeddings is not None else "TF-IDF retrieval"
    print(f"Outfit assistant ready ({OLLAMA_MODEL if use_llm else 'no LLM'}, {mode}). Type 'quit' to exit.")
    while True:
        msg = input("\nYou: ").strip()
        if msg.lower() in {"quit", "exit", "done"}:
            break
        if not msg:
            continue
        plan, answer = rag.ask(msg, use_llm)
        print(f"[search: {plan['query']!r}, max_price={plan['max_price']}, min_price={plan['min_price']}]")
        print(f"\nStylist: {answer}")


if __name__ == "__main__":
    main()
