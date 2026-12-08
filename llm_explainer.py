"""Optional Ollama-backed explanations for the recommenders (the "generation" step of RAG)."""
import json
import os
import sys
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def chat(messages, json_mode=False, timeout=120):
    """Send chat messages to Ollama and return the reply text. Raises on connection errors."""
    body = {"model": OLLAMA_MODEL, "messages": messages, "stream": False}
    if json_mode:
        body["format"] = "json"
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read())["message"]["content"].strip()


def embed(texts, timeout=300):
    """Return one embedding vector (list of floats) per text using Ollama's embedding model."""
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", data=json.dumps({"model": EMBED_MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read())["embeddings"]


def explain_recommendations(history_names, recommendations, timeout=120):
    """Return a short LLM explanation of the recommendations, or None if Ollama is unavailable.

    `recommendations` is the DataFrame returned by a recommender (name, retailPrice, outfit_tags).
    """
    if recommendations is None or recommendations.empty:
        return None

    candidates = "\n".join(
        f"- {row['name']} | {row['retailPrice']} | {row['outfit_tags']}"
        for _, row in recommendations.iterrows()
    )
    prompt = (
        "You are a fashion stylist for a clothing-rental service. The customer looked at:\n"
        + "\n".join(f"- {n}" for n in history_names)
        + "\n\nA recommender retrieved these catalogue items:\n"
        + candidates
        + "\n\nUsing ONLY the items above, explain in one short sentence each why they suit the customer, "
        "then suggest one complete outfit combination. Do not invent items."
    )
    try:
        return chat([{"role": "user", "content": prompt}], timeout=timeout)
    except Exception as exc:
        print(f"(LLM explanation skipped: {exc})")
        return None


def print_explanation(history_names, recommendations):
    if "--no-llm" in sys.argv:
        return
    text = explain_recommendations(history_names, recommendations)
    if text:
        print(f"\nLLM stylist ({OLLAMA_MODEL}):\n{text}")
